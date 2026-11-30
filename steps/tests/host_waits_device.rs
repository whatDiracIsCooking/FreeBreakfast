//! The host waits of the chain on a card (tier 4): each read of several
//! copies at once is one host wait, counted by `sync_meter`
//! (`docs/gpu_layer.md`, "The runtime").
//!
//! The SCF loop's count is exact, by its sites: each iteration makes one
//! turn read (its energy, residual and two flags, three copies) and one
//! J/K pass, whose ring waits on each GPU once per aux batch that made a
//! copy: a streamed batch's rows, every batch's on the pass that fills
//! the resident rows, and each ring buffer's gather tables at its first
//! batch, joined with its rows when it has them; on several GPUs the pass also
//! reads the density back once and joins its broadcast once, reads each
//! GPU's J and K fragments back in one wait per GPU (two copies), and
//! waits once on the sums' upload (two copies); with `[scf] replicated`
//! no density is read back or broadcast, each GPU holding its own, and
//! the turn read is still one, gpu0's. The converged orbitals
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
/// two GPUs of the card with one aux batch each, and on those two with the
/// SCF's turn replicated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_read_of_several_copies_is_one_host_wait() {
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
        let eri = one.plan.output(EriStep);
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
            scf.meter().syncs,
            after - before
        );
        assert_eq!(
            scf.meter().syncs,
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
        let eri = two.plan.output(EriStep);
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
            scf.meter().syncs,
            after - before
        );
        // The turn read, the density's read and broadcast, one pass wait per
        // GPU, one fragment read per GPU and the sums' upload.
        let per_iteration = 1 + 2 + 2 + 2 + 1;
        assert_eq!(
            scf.meter().syncs,
            iterations * per_iteration + 1,
            "two GPUs: {per_iteration} waits each iteration, and the orbitals' read"
        );
    }

    // The turn replicated on both: still one turn read, gpu0's; no density
    // is read back or broadcast, since each GPU holds its own; and the
    // guess's eigenvalues are read once, on gpu0, before the first turn,
    // as on any fresh run (outside the loop's meter).
    let mut config = common::chain("h2o.xyz");
    config.resources.devices = [0, 0].into();
    config.scf.as_mut().unwrap().replicated = true;
    let two = run(config, Backing::Real).expect("the chain runs");
    let scf = two.plan.output(ScfStep);
    assert!(scf.converged());
    let iterations = scf.iterations() as u64;
    // The turn read, one pass wait per GPU, one fragment read per GPU and
    // the sums' upload to both.
    let per_iteration = 1 + 2 + 2 + 1;
    assert_eq!(
        scf.meter().syncs,
        iterations * per_iteration + 1,
        "two GPUs, replicated: {per_iteration} waits each iteration, and the orbitals' read"
    );
}
