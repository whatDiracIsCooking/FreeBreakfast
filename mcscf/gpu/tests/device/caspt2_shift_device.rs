//! `fb_mcscf::caspt2`'s shifts on GPU 0 (tier 4; `docs/caspt2.md`, "The
//! shifts", "The bars"): each class's `shifted_class_energy` at every
//! case of `tests/data/caspt2/`, its inputs `caspt2_fixture.rs`'s.
//!
//! - **The shifted energies** (`shifted_energies_match_the_oracle`): at
//!   the manifest's real and imaginary shifts, each class's E_shift
//!   against the oracle's shifted uncoupled energy and its corrected E2
//!   against the oracle's corrected one, within 1e-9 hartree: the cut's
//!   kept range, one floor in both, as the unshifted bar; the shift moves
//!   no eigenvalue.
//! - **A shift of 0** (`a_zero_shift_is_the_unshifted_run`): at
//!   `Shift::new(0.0, 0.0)` each class's E_shift, E2 and amplitudes are
//!   `class_energy`'s, bitwise, in the same run.
//!
//! One run each, the bars by that analysis (`docs/testing.md`,
//! "Acceptance criteria: one run, a bar from analysis").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_core_gpu::budget::Budget;
use fb_core_gpu::device::{GpuResources, syevd_lwork};
use fb_mcscf::caspt2::classes::{class_energy, class_scratch, shifted_class_energy};
use fb_mcscf::caspt2::{Inputs, Shift};
use fb_mcscf::nevpt2::pc::ClassEnergy;
use fb_mcscf::nevpt2::sc::{Batch, Class};

use crate::caspt2_fixture::{CASES, Case, OnCard, ledger};

/// The eight classes.
const CLASSES: [Class; 8] = [
    Class::Sijrs,
    Class::Sijr,
    Class::Srsi,
    Class::Srs,
    Class::Sij,
    Class::Sir,
    Class::Sr,
    Class::Si,
];
/// A shifted or corrected uncoupled energy against the oracle's, hartree.
const ENERGY: f64 = 1e-9;

/// The class's uncoupled energy at `shift`, and with `None` its
/// unshifted `class_energy`, over the scratch of its widest batch.
fn energy(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    shift: Option<Shift>,
) -> (ClassEnergy, f64) {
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
    let (h, hi, w, i) = (&mut host, &mut host_info, &mut work, &mut info);
    let got = match shift {
        Some(shift) => {
            shifted_class_energy(gpu, class, inputs, Batch::Budget, shift, 0.0, h, hi, w, i)
        }
        None => class_energy(gpu, class, inputs, Batch::Budget, h, hi, w, i).map(|e| {
            let energy = e.energy;
            (e, energy)
        }),
    };
    got.unwrap_or_else(|e| panic!("{class:?}: {e}"))
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn shifted_energies_match_the_oracle() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let case = Case::read(name);
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        let shifts = &case.record["shifts"];
        let value = |key: &str| shifts[key].as_f64().expect("a shift");
        let runs = [
            ("real", Shift::new(value("real"), 0.0).unwrap()),
            ("imaginary", Shift::new(0.0, value("imaginary")).unwrap()),
        ];
        for (key, shift) in runs {
            let want = &case.record["energies"][key];
            for class in CLASSES {
                let of = |which: &str| {
                    want[which][format!("{class:?}")]
                        .as_f64()
                        .expect("an uncoupled energy")
                };
                let (got, corrected) = energy(&budget, &gpu, class, &inputs, Some(shift));
                for (what, got, want) in [
                    ("shifted", got.energy, of("uncoupled")),
                    ("corrected", corrected, of("uncoupled_corrected")),
                ] {
                    let miss = (got - want).abs();
                    assert!(
                        miss <= ENERGY,
                        "{name}: {class:?}'s {key} {what} energy {got} off the oracle's {want} \
                         by {miss:e}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_zero_shift_is_the_unshifted_run() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let zero = Shift::new(0.0, 0.0).unwrap();
    for name in CASES {
        let case = Case::read(name);
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        for class in CLASSES {
            let (plain, _) = energy(&budget, &gpu, class, &inputs, None);
            let (shifted, corrected) = energy(&budget, &gpu, class, &inputs, Some(zero));
            let bits = |e: &ClassEnergy| {
                let g: Vec<u64> = e.g.iter().map(|v| v.to_bits()).collect();
                (e.energy.to_bits(), g)
            };
            assert_eq!(
                bits(&plain),
                bits(&shifted),
                "{name}: {class:?} at a shift of 0 is not class_energy's bitwise"
            );
            assert_eq!(
                corrected.to_bits(),
                plain.energy.to_bits(),
                "{name}: {class:?}'s corrected energy at a shift of 0 is not its energy"
            );
        }
    }
}
