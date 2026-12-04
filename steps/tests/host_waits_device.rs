//! The host waits of the chain on a card (tier 4): each read of several
//! copies at once is one host wait, counted by `sync_meter`
//! (`docs/gpu_layer.md`, "The runtime").
//!
//! The SCF loop's count, its `loop` scope's, is exact, by its sites, and
//! without `sync_stages` (the default) its stages add none: each iteration makes one
//! turn read (its energy, residual and two flags, three copies) and one
//! J/K pass, whose ring waits on each GPU once per aux batch that made a
//! copy: a streamed batch's rows, every batch's on the pass that fills
//! the resident rows, and each ring buffer's gather tables at its first
//! batch, joined with its rows when it has them; on several GPUs the pass also
//! reads the density back once and joins its broadcast once, reads each
//! GPU's J and K fragments back in one wait per GPU (two copies), and
//! waits once on the sums' upload (two copies). The converged orbitals
//! are one more read (four copies). Water, closed shell, so one density.
//! The whole run's count, the eri build's screen and rings and the
//! localization's turn reads among it, is printed.
//!
//! One test, so nothing else in the process waits while it counts.

mod common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::device::sync_meter;
use fb_core_gpu::flow::Bus;
use fb_steps::{EriStep, LocalizationTable, MainBus, ScfStep, run};

/// Each read of several copies is one host wait: water on one GPU with
/// its J/K passes in several aux batches through a ring of two, then on
/// two GPUs of the card with one aux batch each.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_read_of_several_copies_is_one_host_wait() {
    // FULL CHAIN: the SCF loop's host waits are what is counted.
    let ring = 2;
    let mut config = common::chain("h2o.xyz");
    let at = {
        let bus = MainBus::setup(config.clone(), Backing::Dry).unwrap();
        EriStep::least_mem_per_gpu(&bus.shared().dims, ring)
    };
    let eri = config.eri.as_mut().unwrap();
    (eri.mem_per_gpu, eri.ring) = (Some(at), ring);
    config.localization = Some(LocalizationTable::default());
    let (before, _) = sync_meter();
    {
        let one = run(config, Backing::Real).expect("the chain runs");
        let (after, _) = sync_meter();
        let scf = one.plan.output(ScfStep);
        let syncs = common::scope(&one, "scf", "loop")
            .expect("the loop")
            .1
            .syncs;
        let eri = one.plan.output(EriStep);
        let eri = eri.fitted().unwrap();
        assert!(scf.converged());
        let w = eri.jk_width();
        let resident = eri.resident_rows()[0];
        let (on_device, streamed) = (
            resident.div_ceil(w) as u64,
            (eri.n_aux() - resident).div_ceil(w) as u64,
        );
        let batches = on_device + streamed;
        assert!(
            batches > ring as u64,
            "the ring comes round: {batches} batches"
        );
        // The first pass fills the resident rows, a copy every batch;
        // after it a resident batch waits only when it is its ring
        // buffer's first, on the tables.
        let later = streamed + on_device.min(ring as u64);
        let iterations = scf.iterations() as u64;
        println!(
            "one GPU: {iterations} iterations, {batches} aux batches a pass, {} pair batches: \
         {} host waits in the SCF loop, {} in the run",
            eri.batches(),
            syncs,
            after - before
        );
        assert_eq!(
            syncs,
            iterations + batches + (iterations - 1) * later + 1,
            "one GPU: a turn read each iteration, a wait per aux batch that made a copy, and the \
             orbitals' read"
        );
    }

    let mut config = common::chain("h2o.xyz");
    config.resources.devices = [0, 0].into();
    let (before, _) = sync_meter();
    {
        let two = run(config, Backing::Real).expect("the chain runs");
        let (after, _) = sync_meter();
        let scf = two.plan.output(ScfStep);
        let syncs = common::scope(&two, "scf", "loop")
            .expect("the loop")
            .1
            .syncs;
        let eri = two.plan.output(EriStep);
        let eri = eri.fitted().unwrap();
        assert!(scf.converged());
        // The longer share is the first, `n_aux / 2` rounded up.
        assert!(
            eri.n_aux().div_ceil(2) <= eri.jk_width(),
            "one aux batch a GPU by default: {} of {}",
            eri.jk_width(),
            eri.n_aux()
        );
        let iterations = scf.iterations() as u64;
        println!(
            "two GPUs of the card: {iterations} iterations: {} host waits in the SCF loop, {} in \
         the run",
            syncs,
            after - before
        );
        // The turn read, the density's read and broadcast, one pass wait per
        // GPU, one fragment read per GPU and the sums' upload; and once,
        // before the first pass, the fill's one wait per GPU (the other
        // GPU's columns of its resident rows, all in its pinned staging).
        let per_iteration = 1 + 2 + 2 + 2 + 1;
        let fill = if eri.resident_rows().iter().any(|&rows| rows > 0) {
            2
        } else {
            0
        };
        assert_eq!(
            syncs,
            iterations * per_iteration + fill + 1,
            "two GPUs: {per_iteration} waits each iteration, the fill's {fill}, and the \
             orbitals' read"
        );
    }
}
