//! `fb_mcscf::caspt2::classes` on GPU 0 (tier 4; `docs/caspt2.md`, "The
//! bars"): the eight classes at every case of `tests/data/caspt2/` (the
//! converged, the CASCI and the seeded random ones, and the frozen O 1s),
//! each from the oracle's f, E0 and B in its orbitals, F^I from its h and
//! B, dm1 to dm3 of the case's CI vector on the host, and dm4f by
//! `fb_ci::rdm::rdm4_f` over the state's f_tu.
//!
//! - **The blocks** (`metric_and_fock_block_match_the_oracle`): S and A by
//!   `class_block` against the oracle's metric and H0 at its tuple of
//!   distinct external indices, within 1e-10, the same sums in another
//!   order: the oracle's direct block is c S and c (A + (Δ + E0) S), c 2
//!   for Sijr and Srsi and 1 for the rest (`classes`' module page), its
//!   labels PC's but Sr's and Si's (`relabel`). Sijrs has no block: the
//!   oracle's H0 is its metric times Δ + E0, A = 0.
//! - **The uncoupled energies** (`uncoupled_energies_match_the_oracle`):
//!   each class's `class_energy`, at the widest batch the scratch holds,
//!   against the manifest's unshifted uncoupled energy, within 1e-9
//!   hartree: the cut's kept range, one floor in both; and their sum
//!   against the oracle's eight summed, within the same 1e-9, the eight
//!   misses' sum of terms each far under it.
//! - **The batch** (`a_batch_of_one_is_the_widest`): each class at a
//!   batch of one against the widest, within 1e-12 hartree in the same
//!   run: the finish only reassociates the class's sum.
//!
//! One run each, the bars by that analysis (`docs/testing.md`,
//! "Acceptance criteria: one run, a bar from analysis"). The cases, their
//! inputs and `relabel` are `caspt2_fixture.rs`'s.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_core_gpu::budget::Budget;
use fb_core_gpu::device::{GpuResources, syevd_lwork};
use fb_mcscf::caspt2::Inputs;
use fb_mcscf::caspt2::classes::{block_scratch, class_block, class_energy, class_scratch};
use fb_mcscf::nevpt2::sc::{Batch, Class};

use crate::caspt2_fixture::{CASES, Case, OnCard, largest, ledger, read, relabel};
use crate::nevpt2_reference::npy;

/// The eight classes, each with the factor of the oracle's direct block
/// over S.
const CLASSES: [(Class, f64); 8] = [
    (Class::Sijrs, 1.0),
    (Class::Sijr, 2.0),
    (Class::Srsi, 2.0),
    (Class::Srs, 1.0),
    (Class::Sij, 1.0),
    (Class::Sir, 1.0),
    (Class::Sr, 1.0),
    (Class::Si, 1.0),
];
/// S and H0 against the oracle's.
const BLOCK: f64 = 1e-10;
/// An uncoupled energy against the oracle's, hartree.
const ENERGY: f64 = 1e-9;
/// A batch of one against the widest, hartree.
const BATCH: f64 = 1e-12;

/// The class's uncoupled energy at `batch`, over the scratch of its
/// widest batch.
fn energy(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    batch: Batch,
) -> f64 {
    let c = inputs.space.counts;
    let d = match class {
        Class::Sijr | Class::Srsi => c.act,
        Class::Srs | Class::Sij => c.act * c.act,
        Class::Sr | Class::Si => c.act.pow(3),
        Class::Sir => 2 * c.act * c.act,
        Class::Sijrs => 0,
    };
    let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap();
    let (device, pinned) = class_scratch(class, &c, Batch::Width(0), lwork).unwrap();
    let mut work = budget.device::<f64>(0, device.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let got = class_energy(
        gpu,
        class,
        inputs,
        batch,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
    .unwrap_or_else(|e| panic!("{class:?}: {e}"));
    got.energy
}

/// Δ at the oracle's tuple of distinct external indices.
fn delta(class: Class, case: &Case) -> f64 {
    let ec = &case.canonical.e_core[case.space.frozen..];
    let ev = &case.canonical.e_virt;
    match class {
        Class::Sijrs => ev[0] + ev[1] - ec[0] - ec[1],
        Class::Sijr => ev[0] - ec[0] - ec[1],
        Class::Srsi => ev[0] + ev[1] - ec[0],
        Class::Srs => ev[0] + ev[1],
        Class::Sij => -ec[0] - ec[1],
        Class::Sir => ev[0] - ec[0],
        Class::Sr => ev[0],
        Class::Si => -ec[0],
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn metric_and_fock_block_match_the_oracle() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let on = gpu.stream();
    for name in CASES {
        let case = Case::read(name);
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        let dir = format!("caspt2/{name}");
        for (class, factor) in CLASSES {
            let file = format!(
                "{}/tests/data/{dir}/metric_{class:?}.npy",
                env!("CARGO_MANIFEST_DIR")
            );
            if !std::path::Path::new(&file).exists() {
                continue;
            }
            let (metric, h0) = (
                npy(&dir, &format!("metric_{class:?}")),
                npy(&dir, &format!("h0_{class:?}")),
            );
            let shift = delta(class, &case) + case.e0;
            if class == Class::Sijrs {
                let miss = (h0[0] - metric[0] * shift).abs();
                assert!(
                    miss <= BLOCK,
                    "{name}: Sijrs's H0 off its metric times Δ + E0 by {miss:e}"
                );
                continue;
            }
            let d = metric.len().isqrt();
            let mut s = budget.device::<f64>(0, d * d);
            let mut a = budget.device::<f64>(0, d * d);
            let mut work =
                budget.device::<f64>(0, block_scratch(class, &case.space.counts).unwrap());
            let mut host = Some(budget.pinned::<f64>(0, d * d));
            class_block(&gpu, class, &inputs, &mut host, &mut s, &mut a, &mut work).unwrap();
            let (s, a) = (read(&budget, on, &s), read(&budget, on, &a));
            // The oracle's d × d are Fortran order over its labels; S and
            // A row-major over PC's: compared element for element, S
            // symmetric and A by the oracle's H0 symmetric to its 1e-12.
            let n = case.space.counts.act;
            let pc = |k: usize| relabel(class, n, k);
            let at = |k: usize| pc(k % d) * d + pc(k / d);
            let s_t: Vec<f64> = (0..d * d).map(|k| factor * s[at(k)]).collect();
            let h_t: Vec<f64> = (0..d * d)
                .map(|k| factor * (a[at(k)] + shift * s[at(k)]))
                .collect();
            let miss = largest(&s_t, &metric);
            assert!(
                miss <= BLOCK,
                "{name}: {class:?}'s metric off the oracle's by {miss:e}"
            );
            let miss = largest(&h_t, &h0);
            assert!(
                miss <= BLOCK,
                "{name}: {class:?}'s H0 off the oracle's by {miss:e}"
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn uncoupled_energies_match_the_oracle() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let case = Case::read(name);
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        let (mut sum, mut want_sum) = (0.0, 0.0);
        for (class, _) in CLASSES {
            let want = case.record["energies"]["none"]["uncoupled"][format!("{class:?}")]
                .as_f64()
                .expect("an uncoupled energy");
            let got = energy(&budget, &gpu, class, &inputs, Batch::Budget);
            let miss = (got - want).abs();
            assert!(
                miss <= ENERGY,
                "{}: {class:?}'s uncoupled energy {got} off the oracle's {want} by {miss:e}",
                case.name
            );
            sum += got;
            want_sum += want;
        }
        let miss = (sum - want_sum).abs();
        assert!(
            miss <= ENERGY,
            "{}: the eight uncoupled energies' sum {sum} off the oracle's {want_sum} by {miss:e}",
            case.name
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_batch_of_one_is_the_widest() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in ["h2o_631g_cas44_random", "h2o_631g_cas44_casscf_fc"] {
        let case = Case::read(name);
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        for (class, _) in CLASSES {
            let widest = energy(&budget, &gpu, class, &inputs, Batch::Budget);
            let one = energy(&budget, &gpu, class, &inputs, Batch::Width(1));
            let miss = (one - widest).abs();
            assert!(
                miss <= BATCH,
                "{name}: {class:?} at a batch of one off the widest by {miss:e}"
            );
        }
    }
}
