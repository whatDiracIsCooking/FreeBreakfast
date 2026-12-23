//! Open-shell CASPT2 of `fb_mcscf::caspt2` on GPU 0 (tier 4;
//! `docs/caspt2.md`, "Open shells", "The bars"), from the oracle's
//! committed `(h, B)` and CI vectors (`caspt2_open_shell.json`): NH2's
//! doublet and CH2's triplet, each over its (N_α, N_β) strings at
//! M_S = S, the RDMs spin-summed.
//!
//! - **The totals** (`open_shell_totals_match_the_goldens`): the state
//!   body, unshifted, at the real and the imaginary shift and at the IPEA
//!   shift: E0 within 1e-10 (the Fock's rounding), E_shift, E2 and the
//!   total within 1e-8 hartree, the coupled total's bar at a residual of
//!   1e-10, as the closed shells'.
//! - **The uncoupled class energies**
//!   (`open_shell_uncoupled_class_energies_match_the_goldens`): each
//!   class's uncoupled energy of the coupled solve over the oracle's
//!   inputs, shifted and corrected, at each of the four, within 1e-9
//!   hartree, the cut's kept range.
//! - **Another spin** (`a_root_of_another_spin_is_refused`): water's
//!   CAS(2,2) strings, a singlet's, holding the triplet's M_S = 0
//!   component, ⟨S²⟩ = 2, is `Unsupported` naming the root and its ⟨S²⟩.
//!
//! One run, the bars by that analysis (`docs/testing.md`, "Acceptance
//! criteria: one run, a bar from analysis").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::device::{GpuResources, syevd_lwork};
use fb_mcscf::caspt2::{CLASSES, Options, Shift, solve, solve_scratch};

use crate::caspt2_fixture::{Case, OPEN_SHELLS, OnCard, ledger, state};

/// E0 against the oracle's.
const E0: f64 = 1e-10;
/// E_shift, E2 and the total against the oracle's, hartree.
const TOTAL: f64 = 1e-8;
/// An uncoupled class energy against the oracle's, hartree.
const UNCOUPLED: f64 = 1e-9;
/// The solve's stop for the bars above.
const RESIDUAL: f64 = 1e-10;

/// The manifest's four runs of `case`: each key, its shift and its IPEA.
fn shifts(case: &Case) -> [(&'static str, Shift, f64); 4] {
    let value = |key: &str| case.record["shifts"][key].as_f64().expect("a shift");
    [
        ("none", Shift::None, 0.0),
        ("real", Shift::new(value("real"), 0.0).unwrap(), 0.0),
        (
            "imaginary",
            Shift::new(0.0, value("imaginary")).unwrap(),
            0.0,
        ),
        ("ipea", Shift::None, value("ipea")),
    ]
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn open_shell_totals_match_the_goldens() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in OPEN_SHELLS {
        let case = Case::open_shell(name);
        let e_ref = case.record["e_ref"].as_f64().expect("e_ref");
        for (key, shift, ipea) in shifts(&case) {
            let got = state(&gpu, &case, (&case.ci, e_ref), (shift, ipea), RESIDUAL)
                .unwrap_or_else(|e| panic!("{name} {key}: {e}"));
            let want = &case.record["energies"][key];
            let of = |which: &str| want[which].as_f64().expect("a coupled total");
            println!(
                "{name} {key}: E0 {:.12} E_shift {:.12} E2 {:.12}, {} sweeps, residual {:.2e}",
                got.e0, got.e_shift, got.e2, got.iterations, got.residual
            );
            let norm = 1.0 / got.weight - 1.0;
            for (what, got, want, bar) in [
                ("E0", got.e0, case.e0, E0),
                ("E_shift", got.e_shift, of("total"), TOTAL),
                ("E2", got.e2, of("corrected"), TOTAL),
                ("the total", got.total, e_ref + of("corrected"), TOTAL),
                ("<Psi1|Psi1>", norm, of("norm"), TOTAL),
            ] {
                let miss = (got - want).abs();
                assert!(
                    miss <= bar,
                    "{name} {key}: {what} {got} is off the oracle's {want} by {miss:e}"
                );
            }
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn open_shell_uncoupled_class_energies_match_the_goldens() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in OPEN_SHELLS {
        let case = Case::open_shell(name);
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        let n = case.space.counts.act;
        let largest = n.pow(3).max(2 * n * n).max(1);
        let lwork = syevd_lwork(1..=largest, |k| gpu.syevd_lwork(k)).unwrap();
        let (device, pinned) = solve_scratch(&case.space, lwork).unwrap();
        let mut work = budget.device::<f64>(0, device.max(1));
        let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
        let mut info = budget.device::<i32>(0, 1);
        let mut host_info = Some(budget.pinned::<i32>(0, 1));
        let options = Options {
            tolerance: RESIDUAL,
            ..Options::default()
        };
        for (key, shift, ipea) in shifts(&case) {
            let solution = solve(
                &gpu,
                &inputs,
                (shift, ipea),
                &options,
                &mut host,
                &mut host_info,
                &mut work,
                &mut info,
            )
            .unwrap_or_else(|e| panic!("{name} {key}: {e}"));
            let want = &case.record["energies"][key];
            for (solved, class) in solution.classes.iter().zip(CLASSES) {
                assert_eq!(solved.class, class);
                for (what, got, field) in [
                    ("uncoupled", solved.uncoupled, "uncoupled"),
                    ("corrected", solved.corrected, "uncoupled_corrected"),
                ] {
                    let want = want[field][format!("{class:?}")]
                        .as_f64()
                        .expect("an uncoupled energy");
                    let miss = (got - want).abs();
                    assert!(
                        miss <= UNCOUPLED,
                        "{name} {key}: {class:?}'s {what} energy {got} off the oracle's {want} \
                         by {miss:e}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_root_of_another_spin_is_refused() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let case = Case::read("h2o_631g_cas22_casscf");
    assert_eq!(case.electrons, (1, 1), "a singlet's strings");
    // c[α][β] antisymmetric under the swap: the triplet's M_S = 0 component.
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let triplet = [0.0, s, -s, 0.0];
    let refused = state(&gpu, &case, (&triplet, 0.0), (Shift::None, 0.0), RESIDUAL)
        .expect_err("a triplet in a singlet's reference is refused");
    let message = refused.to_string();
    println!("{message}");
    assert_eq!(refused.kind, ErrorKind::Unsupported, "{message}");
    assert!(
        message.contains("caspt2 root 0") && message.contains("<S^2> = 2.0000"),
        "the refusal names the root and its <S^2>: {message}"
    );
}
