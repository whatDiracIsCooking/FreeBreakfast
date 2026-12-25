//! The ERI step on a card (tier 4, device 0): B from the build's ring of
//! two equals B from the ring of one, on water in cc-pVDZ / cc-pVDZ-JKFIT
//! at forced batches (`[eri] mem_per_gpu` twice the least that holds a
//! batch, so several pair batches go through each ring).
//!
//! The bar is 1e-10 of B's largest element (`docs/testing.md`, "The
//! steps' tests"): the same
//! kernels and fits in a different order and at different batch widths,
//! the blocked triangular solve's blocking changing with the width, its
//! forward error a modest multiple of `ε κ(L)` on a metric whose
//! condition water's JKFIT keeps far under 1e5.
//!
//! The screen, on benzene at 1e-4, which drops 42 of its 1485 shell pairs
//! (water drops none short of 1e-1): a dropped
//! pair's columns of B are zero, and the unscreened B's same columns have
//! a 2-norm under the threshold (`Σ_Q B_Q,mn² = (mn|mn)_DF <= (mn|mn)`,
//! the fit a projection, and a pair's bound, carried to the spherical
//! functions by its class's factor, at least its largest
//! `sqrt((mn|mn))`), and those 2-norms summed are within the build's
//! reported `dropped_bound`; every other column is the unscreened one
//! within the bar above. At 0 nothing is dropped.
//!
//! With `[eri] mem_per_gpu` unset the resident rows are the remainder of
//! the card's device cap: water's chain keeps every row, and benzene's
//! `eri` held to a written cap keeps part, each the bytes the dry budget
//! of the same config reports, exactly, and the host bytes of those rows
//! its dry budget gives back. Water's chain, every row resident, has given
//! B's host bytes back by the end of its SCF, the bytes its dry budget
//! names; at a limit that holds about half the rows it has given back
//! theirs and streamed the rest from the host at the recorded energy; at
//! the least limit, no row resident, B stays on the host. `--budget-only`'s
//! budget on the card (`Backing::DryOnCards`) is the run's table, text for
//! text, at a written cap that leaves part of B, and allocates nothing.

use crate::common;

use fb_core_gpu::budget::{Backing, Kind};
use fb_core_gpu::flow::{Bus, Dag, Executor};
use fb_steps::{EriStep, MainBus, MetricStep, ScfStep, plan, run};

use common::{ENERGY_BAR, WATER_ENERGY, amdgpu_process_vram, converged, max_abs_difference};
use fb_core::primitives::max_abs;

/// Water's B, through a ring of `ring`, at `mem_per_gpu`, and its batches.
fn b_of(ring: usize, mem_per_gpu: u64) -> (Vec<f64>, usize) {
    let (b, batches, _, _) = screened("h2o.xyz", ring, Some(mem_per_gpu), 0.0);
    (b, batches)
}

/// `xyz`'s B at `[eri] schwarz_threshold = threshold`, through a ring of
/// `ring` at `mem_per_gpu` (the default when `None`), its batches, the
/// pairs the screen dropped and their bound (`EriManager::dropped_bound`),
/// and B's row length.
fn screened(
    xyz: &str,
    ring: usize,
    mem_per_gpu: Option<u64>,
    threshold: f64,
) -> (Vec<f64>, usize, (usize, f64), usize) {
    let mut config = common::config(xyz, "cc-pvdz", Some("cc-pvdz-jkfit"));
    let eri = config.options_mut::<EriStep>();
    (eri.mem_per_gpu, eri.ring, eri.schwarz_threshold) = (mem_per_gpu, ring, threshold);
    let plan = plan(MainBus::setup(config, Backing::Real).unwrap()).unwrap();
    let executor = Executor::new(4);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let eri = plan.output(EriStep);
    let eri = eri.fitted().unwrap();
    (
        eri.b_whole().unwrap().0,
        eri.batches(),
        (eri.dropped_pairs(), eri.dropped_bound()),
        eri.n_col(),
    )
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn b_from_the_ring_of_two_equals_the_ring_of_one_on_water() {
    let _card = common::hold_the_card();
    let config = common::config("h2o.xyz", "cc-pvdz", Some("cc-pvdz-jkfit"));
    let dims = MainBus::setup(config, Backing::Dry)
        .unwrap()
        .shared()
        .dims
        .clone();
    let mem = 2 * EriStep::least_mem_per_gpu(&dims, 2).max(EriStep::least_mem_per_gpu(&dims, 1));
    let (two, batches_two) = b_of(2, mem);
    let (one, batches_one) = b_of(1, mem);
    println!("water: {batches_two} pair batches through two, {batches_one} through one");
    assert!(batches_two > 2 && batches_one > 1, "several batches each");
    let largest = max_abs(&two);
    let worst = max_abs_difference(&two, &one);
    println!("max |B₂ - B₁| = {worst:e}, max |B| = {largest:e}");
    assert!(largest > 0.1, "B is not empty");
    assert!(
        !worst.is_nan() && worst <= 1e-10 * largest,
        "{worst:e} > 1e-10 × {largest:e}"
    );
}

/// The screen on benzene ([the module doc](self)): at `THRESHOLD` it drops
/// pairs, their columns zero, each under the threshold unscreened and
/// their 2-norms summed within the reported bound, and leaves every other
/// column; at 0 it drops none.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_screen_zeroes_only_columns_under_the_threshold_on_benzene() {
    let _card = common::hold_the_card();
    const THRESHOLD: f64 = 1e-4;
    const XYZ: &str = "benzene.xyz";
    let (all, _, none, n_col) = screened(XYZ, 2, None, 0.0);
    assert_eq!(none, (0, 0.0), "threshold 0 drops nothing");
    let (some, _, (dropped, bound), _) = screened(XYZ, 2, None, THRESHOLD);
    let largest = max_abs(&all);
    let column = |b: &[f64], c: usize| b.iter().skip(c).step_by(n_col).copied().collect::<Vec<_>>();
    let (mut zero, mut worst_dropped, mut summed, mut worst_kept) = (0, 0.0f64, 0.0, 0.0f64);
    for c in 0..n_col {
        let (a, s) = (column(&all, c), column(&some, c));
        if s.iter().all(|&v| v == 0.0) {
            zero += 1;
            let norm = a.iter().map(|v| v * v).sum::<f64>().sqrt();
            worst_dropped = worst_dropped.max(norm);
            summed += norm;
        } else {
            worst_kept = worst_kept.max(max_abs_difference(&a, &s));
        }
    }
    println!(
        "{XYZ} at {THRESHOLD:e}: {dropped} pairs dropped, {zero} of {n_col} columns zero; \
         largest dropped column norm unscreened {worst_dropped:e}, their sum {summed:e} \
         of the reported bound {bound:e}; max |ΔB| kept {worst_kept:e}"
    );
    assert!(dropped > 0 && zero > 0, "the threshold drops pairs");
    assert!(
        worst_dropped < THRESHOLD,
        "{worst_dropped:e} >= {THRESHOLD:e}"
    );
    assert!(summed <= bound, "{summed:e} > the reported {bound:e}");
    assert!(
        !worst_kept.is_nan() && worst_kept <= 1e-10 * largest,
        "{worst_kept:e} > 1e-10 × {largest:e}"
    );
}

/// On one GPU the build places the resident rows on the card and gives
/// their host bytes back, before any pass: water's `eri` with no key,
/// every row resident, holds no host B once built, and its B read back
/// from the card is the B of
/// the least limit, built with no row resident and kept whole on the host,
/// to 1e-10 of its largest element (the bar of
/// `b_from_the_ring_of_two_equals_the_ring_of_one_on_water`: other batch
/// widths, the same fits).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_one_gpu_build_places_the_resident_rows_on_the_card() {
    let _card = common::hold_the_card();
    let built = |mem_per_gpu: Option<u64>| {
        let mut config = common::config("h2o.xyz", "cc-pvdz", Some("cc-pvdz-jkfit"));
        config.options_mut::<EriStep>().mem_per_gpu = mem_per_gpu;
        let mut dag = Dag::new();
        dag.add(MetricStep).add(EriStep);
        let plan = dag
            .build(MainBus::setup(config, Backing::Real).unwrap())
            .unwrap();
        let executor = Executor::new(4);
        plan.budget(&executor).unwrap();
        plan.execute(&executor).unwrap();
        let eri = plan.output(EriStep);
        let eri = eri.fitted().unwrap();
        assert_eq!(eri.passes(), 0, "no pass ran");
        (
            eri.resident_rows()[0],
            eri.n_aux(),
            eri.b().is_some(),
            eri.b_whole().unwrap().0,
        )
    };
    let config = common::config("h2o.xyz", "cc-pvdz", Some("cc-pvdz-jkfit"));
    let dims = MainBus::setup(config, Backing::Dry)
        .unwrap()
        .shared()
        .dims
        .clone();
    let (none, q, host, streamed) = built(Some(EriStep::least_mem_per_gpu(&dims, 2)));
    let (all, _, held, resident) = built(None);
    assert_eq!((none, all), (0, q), "no row resident, then every row");
    assert!(host, "with no row resident B is on the host");
    assert!(!held, "with every row resident the host holds no B");
    let largest = max_abs(&streamed);
    let worst = max_abs_difference(&resident, &streamed);
    println!(
        "water: B on the card against B on the host, max |ΔB| = {worst:e}, max |B| = {largest:e}"
    );
    assert!(largest > 0.1, "B is not empty");
    assert!(
        !worst.is_nan() && worst <= 1e-10 * largest,
        "{worst:e} > 1e-10 × {largest:e}"
    );
}

/// With no key set, water's chain on the card keeps every row of B
/// resident, the remainder finish granted, and the dry budget of
/// the same config reports the same bytes, and the same heap, which holds
/// none of B: the build placed it on the card.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn with_no_key_water_is_fully_resident_and_the_dry_budget_says_so() {
    let _card = common::hold_the_card();
    let budgeted = |backing: Backing| {
        let config = common::chain("h2o.xyz");
        assert_eq!(config.options::<EriStep>().mem_per_gpu, None, "no key");
        let plan = plan(MainBus::setup(config, backing).unwrap()).unwrap();
        let executor = Executor::new(4);
        plan.budget(&executor).unwrap();
        if backing == Backing::Real {
            plan.execute(&executor).unwrap();
        }
        let ledger = plan.bus().ledger();
        let granted = ledger.remainder(0);
        let eri = plan.output(EriStep);
        let eri = eri.fitted().unwrap();
        (
            granted,
            eri.resident_rows().to_vec(),
            eri.n_aux(),
            eri.n_col(),
            (
                ledger.released("eri"),
                ledger.heap_total(),
                eri.b().is_some(),
            ),
        )
    };
    let (dry, _, q, n_col, dry_host) = budgeted(Backing::Dry);
    let (run, rows, .., run_host) = budgeted(Backing::Real);
    println!("water, no key: {rows:?} of {q} rows resident, {run} bytes; dry {dry}");
    assert_eq!(rows, [q], "every row");
    assert_eq!(run, (q * n_col * 8) as u64, "B's bytes");
    assert_eq!(dry, run, "the dry budget's resident bytes are the run's");
    // The host copy: nothing given back, since the host never held a
    // row, the same heap dry and run, and the run holds no host B.
    println!("water, no key: host B (given back, heap, held) dry {dry_host:?}, run {run_host:?}");
    assert_eq!(run_host.0, 0, "nothing to give back");
    assert_eq!((dry_host.0, dry_host.1), (run_host.0, run_host.1));
    assert!(dry_host.2, "a dry budget built nothing");
    assert!(!run_host.2, "the build placed B on the card");
}

/// Water's chain at the least limit, which holds no resident row, keeps B
/// on the host through its SCF, as its dry budget says: nothing given
/// back, the same heap.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn with_rows_streamed_the_host_copy_stays_and_the_dry_budget_says_so() {
    let _card = common::hold_the_card();
    let budgeted = |backing: Backing| {
        let mut config = common::chain("h2o.xyz");
        let dims = MainBus::setup(config.clone(), Backing::Dry)
            .unwrap()
            .shared()
            .dims
            .clone();
        config.options_mut::<EriStep>().mem_per_gpu = Some(EriStep::least_mem_per_gpu(&dims, 2));
        let plan = plan(MainBus::setup(config, backing).unwrap()).unwrap();
        let executor = Executor::new(4);
        plan.budget(&executor).unwrap();
        if backing == Backing::Real {
            plan.execute(&executor).unwrap();
        }
        let ledger = plan.bus().ledger();
        let eri = plan.output(EriStep);
        let eri = eri.fitted().unwrap();
        assert_eq!(eri.resident_rows()[0], 0, "every row is streamed");
        (
            ledger.released("eri"),
            ledger.heap_total(),
            eri.passes(),
            eri.b().is_some_and(|b| b.iter().any(|&v| v != 0.0)),
        )
    };
    let (dry, run) = (budgeted(Backing::Dry), budgeted(Backing::Real));
    println!("water, rows streamed: (given back, heap, passes, B held) dry {dry:?}, run {run:?}");
    assert_eq!((dry.0, dry.1), (0, run.1), "nothing given back, dry");
    assert_eq!(run.0, 0, "nor by the run");
    assert!(
        run.2 > 1 && run.3,
        "B is on the host after the SCF's passes"
    );
}

/// Benzene's metric and `eri` with no key set, held to a written device
/// cap that leaves part of B: the run keeps exactly the rows the dry
/// budget of the same config granted, the whole rows the cap leaves, and
/// the two budgets' device totals are one number, as are their heaps,
/// which hold the rows that stream alone. The plan has no solver
/// work buffer, which a dry budget counts as zero.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn under_a_written_cap_the_run_keeps_the_rows_the_dry_budget_granted() {
    let _card = common::hold_the_card();
    let budgeted = |backing: Backing, cap_mib: Option<u64>| {
        let mut config = common::config("benzene.xyz", "cc-pvdz", Some("cc-pvdz-jkfit"));
        config.resources.device_cap_mib = cap_mib;
        let mut dag = Dag::new();
        dag.add(MetricStep).add(EriStep);
        let plan = dag.build(MainBus::setup(config, backing).unwrap()).unwrap();
        let executor = Executor::new(4);
        plan.budget(&executor).unwrap();
        if backing == Backing::Real {
            plan.execute(&executor).unwrap();
        }
        let ledger = plan.bus().ledger();
        let eri = plan.output(EriStep);
        let eri = eri.fitted().unwrap();
        (
            ledger.remainder(0),
            ledger.device_total(0),
            eri.resident_rows()[0],
            (eri.n_aux(), (eri.n_col() * 8) as u64),
            (ledger.released("eri"), ledger.heap_total()),
        )
    };
    // With no cap, every row; the plan without one is what is left.
    let (all, total, _, (q, row), (_, all_heap)) = budgeted(Backing::Dry, None);
    assert_eq!(all, q as u64 * row);
    let base = total - all;
    let cap_mib = base.div_ceil(1 << 20) + 8;
    let want = ((cap_mib << 20) - base) / row;
    assert!(0 < want && want < q as u64, "the cap leaves part: {want}");
    let (dry, dry_total, .., dry_given) = budgeted(Backing::Dry, Some(cap_mib));
    let (run, run_total, rows, _, run_given) = budgeted(Backing::Real, Some(cap_mib));
    println!(
        "benzene, no key, cap {cap_mib} MiB: {rows} of {q} rows resident, {run} bytes; dry {dry}"
    );
    assert_eq!(dry, want * row, "every whole row the cap leaves");
    assert_eq!(run, dry, "the dry budget's resident bytes are the run's");
    assert_eq!(run_total, dry_total, "and its device total");
    assert_eq!(rows as u64 * row, run, "the manager holds them");
    assert_eq!((dry_given.0, run_given.0), (0, 0), "nothing given back");
    assert_eq!(
        dry_given.1, run_given.1,
        "the dry budget's heap is the run's"
    );
    assert_eq!(
        run_given.1 - all_heap,
        (q as u64 - want) * row,
        "the heap is larger by the rows that stream"
    );
}

/// Water's chain at a limit that holds about half of B's rows: the heap
/// holds the rest alone, as its dry budget says, the build places the
/// resident rows on the card, and every pass streams the rest from the
/// host, at the recorded energy. A streamed row's page never written
/// would read zeros, and the energy would move far past the bar.
///
/// Slow (`docs/testing.md`, "Slow cases"): a dry budget and a chain run;
/// `with_rows_streamed_the_host_copy_stays_and_the_dry_budget_says_so` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn with_part_of_b_resident_the_heap_holds_the_rest_and_the_dry_budget_says_so() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let at = |mem_per_gpu: u64| {
        let mut config = common::chain("h2o.xyz");
        config.options_mut::<EriStep>().mem_per_gpu = Some(mem_per_gpu);
        config
    };
    let rows_at = |mem_per_gpu: u64| {
        let plan = plan(MainBus::setup(at(mem_per_gpu), Backing::Dry).unwrap()).unwrap();
        plan.budget(&Executor::new(2)).unwrap();
        let eri = plan.output(EriStep);
        let eri = eri.fitted().unwrap();
        (eri.resident_rows()[0], eri.n_aux())
    };
    // The limit at which half the rows are first resident, by bisection
    // between the least, no row, and a GiB, every row.
    let dims = MainBus::setup(at(1 << 30), Backing::Dry)
        .unwrap()
        .shared()
        .dims
        .clone();
    let (mut lo, mut hi) = (EriStep::least_mem_per_gpu(&dims, 2), 1u64 << 30);
    let half = rows_at(hi).1 / 2;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if rows_at(mid).0 >= half {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let dry = run(at(hi), Backing::Dry).unwrap();
    let whole = run(at(1 << 30), Backing::Dry).unwrap();
    let real = converged(at(hi));
    let (ledger, eri) = (real.plan.bus().ledger(), real.plan.output(EriStep));
    let eri = eri.fitted().unwrap();
    let (rows, q, row) = (
        eri.resident_rows()[0],
        eri.n_aux(),
        (eri.n_col() * 8) as u64,
    );
    let (e, passes) = (real.plan.output(ScfStep).energy(), eri.passes());
    println!(
        "water at {hi} B: {rows} of {q} rows resident, {} bytes given back (dry {}), heap {} \
         (dry {}); {passes} passes, |E - recorded| = {:.1e}",
        ledger.released("eri"),
        dry.plan.bus().ledger().released("eri"),
        ledger.heap_total(),
        dry.plan.bus().ledger().heap_total(),
        (e - WATER_ENERGY).abs()
    );
    assert!(0 < rows && rows < q, "part of B is resident: {rows} of {q}");
    assert_eq!(ledger.released("eri"), 0, "nothing given back");
    assert_eq!(
        ledger.heap_total() - whole.plan.bus().ledger().heap_total(),
        (q - rows) as u64 * row,
        "the heap holds the rows that stream"
    );
    assert_eq!(
        (
            dry.plan.bus().ledger().released("eri"),
            dry.plan.bus().ledger().heap_total()
        ),
        (ledger.released("eri"), ledger.heap_total()),
        "the dry budget's decision and heap are the run's"
    );
    assert!(eri.b().is_none(), "the host copy is no longer all of B");
    assert!(passes > 1, "passes streamed the rest");
    assert!(
        (e - WATER_ENERGY).abs() < ENERGY_BAR,
        "{e} against {WATER_ENERGY}"
    );
}

/// `--budget-only` on a card ([`Backing::DryOnCards`]): benzene's chain with
/// `[eri] mem_per_gpu` unset, at a written device cap that leaves part of
/// B, budgets to the run's table, text for text, and so to its resident
/// rows and the host bytes it gives back; the dry budget with no card
/// does not, since it counts the SCF's and the orthogonalizer's syevd
/// work buffers as zero: their device scratch is smaller, and as many
/// rows or more fit (the three share gpu0's lock, so the ERI's scratch
/// may cover theirs, `docs/memory.md`, "Step scratch"). The budget on the card allocates nothing: no
/// allocation by its ledger, the tree's one way onto the device, and on an
/// AMD card no more of this process's VRAM ([`amdgpu_process_vram`]) after
/// budget mode than before it, so no library's either. On CUDA nothing
/// counts a process's own device memory in a container (the row "No
/// library allocates behind the budget" of `docs/rules/core.md`), and the
/// card's free memory moves with every tenant of the card: another
/// process's allocation in the window failed this case under the gate's
/// card lock, and memory the driver freed raised it. So
/// there the ledger is the witness. The host cap is written, so the host
/// line does not move with the machine between the two setups.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_dry_budget_on_the_card_is_the_runs_table_and_allocates_nothing() {
    let _card = common::hold_the_card();
    let budgeted = |backing: Backing, cap_mib: Option<u64>| {
        let mut config = common::chain("benzene.xyz");
        config.resources.device_cap_mib = cap_mib;
        config.resources.host_cap_mib = Some(8 << 10);
        let plan = plan(MainBus::setup(config, backing).unwrap()).unwrap();
        let before = (backing == Backing::DryOnCards)
            .then(amdgpu_process_vram)
            .flatten();
        plan.budget(&Executor::new(4)).unwrap();
        if let Some(before) = before {
            // This process's alone, and no sibling case of this binary
            // runs in the window (`common::hold_the_card`). Not equal:
            // budget mode allocating anything would raise it, and a lazy
            // free may lower it.
            let after = amdgpu_process_vram().unwrap();
            assert!(
                after <= before,
                "budget mode on the card allocates nothing: {after} B of this process's VRAM \
                 after, {before} B before"
            );
        }
        let ledger = plan.bus().ledger();
        let eri = plan.output(EriStep);
        let eri = eri.fitted().unwrap();
        let scratch: Vec<u64> = ["orthogonalizer", "scf"]
            .into_iter()
            .map(|step| {
                ledger
                    .regions()
                    .into_iter()
                    .find(|r| r.gpu == 0 && r.kind == Kind::Device && r.step == step)
                    .map_or(0, |r| r.bytes)
            })
            .collect();
        (
            ledger.table(),
            ledger.allocations(),
            (ledger.remainder(0), ledger.device_total(0)),
            (eri.n_aux() as u64, (eri.n_col() * 8) as u64),
            (ledger.released("eri"), ledger.heap_total()),
            scratch,
        )
    };
    // The cap: what the plan holds beside B's rows, and 8 MiB more.
    let (_, _, (all, total), _, (_, all_heap), _) = budgeted(Backing::DryOnCards, None);
    let cap_mib = (total - all).div_ceil(1 << 20) + 8;
    let cards = budgeted(Backing::DryOnCards, Some(cap_mib));
    let run = budgeted(Backing::Real, Some(cap_mib));
    let dry = budgeted(Backing::Dry, Some(cap_mib));
    let (q, row) = cards.3;
    let rows_of = |granted: (u64, u64)| granted.0 / row;
    let rows = rows_of(cards.2);
    println!(
        "benzene, no key, cap {cap_mib} MiB: on the card {rows} of {q} rows granted, run {}, \
         dry with no card {}; given back {:?} on the card, {:?} run\n{}",
        rows_of(run.2),
        rows_of(dry.2),
        cards.4,
        run.4,
        cards.0
    );
    assert!(0 < rows && rows < q, "part of B is resident: {rows} of {q}");
    assert_eq!(cards.1, 0, "the budget on the card allocates nothing");
    assert!(run.1 > 0, "the run's does");
    assert!(cards.0.contains("cards: read"), "{}", cards.0);
    assert_eq!(cards.0, run.0, "the run's table, text for text");
    assert_eq!((cards.2, cards.3, cards.4), (run.2, run.3, run.4));
    assert_eq!(cards.2.0, rows * row, "whole rows");
    assert_eq!(cards.4.0, 0, "nothing given back");
    assert_eq!(
        cards.4.1 - all_heap,
        (q - rows) * row,
        "the heap holds the rows that stream"
    );
    assert!(dry.0.contains("cards: none read"), "{}", dry.0);
    for (step, (d, c)) in ["orthogonalizer", "scf"]
        .into_iter()
        .zip(dry.5.iter().zip(&cards.5))
    {
        assert!(
            d < c,
            "with no card {step}'s work buffer counts zero: {d} against {c}"
        );
    }
    assert!(
        rows_of(dry.2) >= rows,
        "with no card as many rows fit: {} against {rows}",
        rows_of(dry.2)
    );
}
