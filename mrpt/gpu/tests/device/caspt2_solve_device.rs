//! `fb_mrpt::caspt2::solve` on GPU 0 (tier 4; `docs/caspt2.md`, "The
//! coupled solve", "The bars"): the coupled first-order solve at every
//! case of `tests/data/caspt2/`, the seeded random ones among them, its
//! inputs `caspt2_fixture.rs`'s.
//!
//! - **The coupled total** (`coupled_totals_match_the_oracle`): unshifted,
//!   at the manifest's real and imaginary shifts and at its IPEA, E_shift
//!   and the corrected E2 against the oracle's coupled `total` and
//!   `corrected` within 1e-8 hartree, the solve stopped at a residual of
//!   1e-10 and its true residual within it: the Hylleraas value is
//!   quadratic in the residual, and the classes' kept ranges, whose
//!   conditioning bounds it, are the uncoupled bar's 1e-9.
//! - **The couplings zeroed** (`zeroed_couplings_are_the_uncoupled_sum`):
//!   with f_it, f_ta and f_ia zeroed, one sweep, and E_shift the eight
//!   classes' own uncoupled energies' sum within 1e-12 hartree: PCG's
//!   first iterate is the uncoupled one, its sums reassociated.
//! - **The budget** (`a_budget_too_small_for_the_amplitudes_is_refused`):
//!   a dry ledger one byte under the plan of `solve_scratch`'s doubles
//!   refuses, naming the step; at its bytes it accepts. No device is read.
//! - **The sweeps** (`a_solve_past_its_sweeps_is_refused`): a cap of two
//!   sweeps under 1e-8 is a `Numerical` naming them.
//! - **No 4-RDM** (`couplings_never_read_the_4rdm`): every coupling, each
//!   way, at U = 1 on seeded amplitudes, the same bitwise over inputs
//!   that hold no dm4f.
//! - **Poles** (`a_pole_or_an_amplitude_past_one_is_refused`): Sijr at a
//!   real shift of minus its least denominator, a pole of exactly 0, and
//!   at 1e-9 above it, an amplitude past 1, each a `Numerical` naming the
//!   class; the register's trip case.
//!
//! One run each, the bars by that analysis (`docs/testing.md`,
//! "Acceptance criteria: one run, a bar from analysis").

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Kind, Ledger};
use fb_core_gpu::device::{GpuResources, part, part_mut, syevd_lwork};
use fb_mrpt::caspt2::classes::{
    block_scratch, class_block, class_scratch, paired, shifted_class_energy,
};
use fb_mrpt::caspt2::sigma_ta::{TaPair, Toward, sigma_ta, sigma_ta_scratch};
use fb_mrpt::caspt2::{Inputs, Options, Shift, Solution, sigma_ia, sigma_it, solve, solve_scratch};
use fb_mrpt::class::{Batch, Class};

use crate::caspt2_fixture::{CASES, Case, OnCard, ledger, read};

/// The coupled totals against the oracle's, hartree.
const TOTAL: f64 = 1e-8;
/// The residual the oracle comparison stops at.
const RESIDUAL: f64 = 1e-10;
/// The zeroed couplings' total against the uncoupled sum, hartree.
const UNCOUPLED: f64 = 1e-12;

/// The largest class basis over `n` active orbitals, at least 1.
fn largest(n: usize) -> usize {
    n.pow(3).max(2 * n * n).max(1)
}

/// The coupled solve of `inputs` at `shift` and `ipea` over scratch sized
/// by `solve_scratch`, stopping at `tolerance`.
fn solved(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    inputs: &Inputs<'_>,
    at: (Shift, f64),
    tolerance: f64,
) -> Result<Solution> {
    let n = inputs.space.counts.act;
    let lwork = syevd_lwork(1..=largest(n), |k| gpu.syevd_lwork(k)).unwrap();
    let (device, pinned) = solve_scratch(&inputs.space, lwork).unwrap();
    let mut work = budget.device::<f64>(0, device.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let options = Options {
        tolerance,
        ..Options::default()
    };
    solve(
        gpu,
        inputs,
        at,
        &options,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
}

/// Slow, the nightly's (`docs/testing.md`, "Slow cases"): about 1.9 s alone
/// on the GH200, against the bar's 1.5 s;
/// [`zeroed_couplings_are_the_uncoupled_sum`] is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn coupled_totals_match_the_oracle() {
    if fb_core::testing::fast_tests() {
        return;
    }
    coupled_totals_match(CASES.map(Case::read));
}

/// The coupled E_shift and E2 at each of `cases`' four shifts against its
/// oracle's.
pub(crate) fn coupled_totals_match(cases: impl IntoIterator<Item = Case>) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for case in cases {
        let name = case.name;
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        let shifts = &case.record["shifts"];
        let value = |key: &str| shifts[key].as_f64().expect("a shift");
        let runs = [
            ("none", Shift::None, 0.0),
            ("real", Shift::new(value("real"), 0.0).unwrap(), 0.0),
            (
                "imaginary",
                Shift::new(0.0, value("imaginary")).unwrap(),
                0.0,
            ),
            ("ipea", Shift::None, value("ipea")),
        ];
        for (key, shift, ipea) in runs {
            let started = std::time::Instant::now();
            let got = solved(&budget, &gpu, &inputs, (shift, ipea), RESIDUAL)
                .unwrap_or_else(|e| panic!("{name} {key}: {e}"));
            let want = &case.record["energies"][key];
            let of = |which: &str| want[which].as_f64().expect("a coupled total");
            println!(
                "{name} {key}: E_shift {:.12} E2 {:.12}, {} sweeps, residual {:.2e}, {:.2} s",
                got.e_shift,
                got.e2,
                got.iterations,
                got.residual,
                started.elapsed().as_secs_f64()
            );
            assert!(
                got.residual <= RESIDUAL,
                "{name} {key}: the true residual {:e} is above {RESIDUAL:e}",
                got.residual
            );
            for (what, got, want) in [
                ("E_shift", got.e_shift, of("total")),
                ("E2", got.e2, of("corrected")),
            ] {
                let miss = (got - want).abs();
                assert!(
                    miss <= TOTAL,
                    "{name} {key}: the coupled {what} {got} is off the oracle's {want} by {miss:e}"
                );
            }
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn zeroed_couplings_are_the_uncoupled_sum() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let case = Case::read(name).without_couplings();
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        let got = solved(&budget, &gpu, &inputs, (Shift::None, 0.0), 1e-8)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let sum: f64 = got.classes.iter().map(|c| c.uncoupled).sum();
        let miss = (got.e_shift - sum).abs();
        assert_eq!(got.iterations, 1, "{name}: zeroed couplings take one sweep");
        assert!(
            miss <= UNCOUPLED,
            "{name}: E_shift {} is off the uncoupled sum {sum} by {miss:e}",
            got.e_shift
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_budget_too_small_for_the_amplitudes_is_refused() {
    let case = Case::read("h2o_631g_cas44_random");
    // A dry budget reads no device: its solvers' work buffers are 0.
    let (device, pinned) = solve_scratch(&case.space, 0).unwrap();
    let bytes = |d: usize| (d * size_of::<f64>()) as u64;
    let plan = |cap: u64| {
        let caps = Caps::read(&[0], &[Some(cap)], None, Backing::Dry).unwrap();
        let ledger = Ledger::new(caps, Backing::Dry, vec![0], false);
        let step = ledger.budget("caspt2");
        step.scratch(0, Kind::Device, bytes(device) as usize);
        step.scratch(0, Kind::Pinned, bytes(pinned) as usize);
        let done = ledger.finish(&["caspt2"], &[vec![]]);
        (done, ledger.device_total(0))
    };
    // The plan's whole device charge, its BLAS workspace included, is the
    // least cap that holds it.
    let (roomy, total) = plan(u64::MAX);
    assert!(
        roomy.is_ok(),
        "an uncapped budget holds the solve: {roomy:?}"
    );
    assert!(
        plan(total).0.is_ok(),
        "a cap at the plan's {total} bytes holds it"
    );
    let refused = plan(total - 1)
        .0
        .expect_err("a budget a byte short is refused");
    let message = refused.to_string();
    println!("{message}");
    assert!(
        message.contains("caspt2"),
        "the refusal names the step: {message}"
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_pole_or_an_amplitude_past_one_is_refused() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let case = Case::read("h2o_631g_cas44_random");
    let card = OnCard::new(&budget, &gpu, &case);
    let inputs = card.inputs(&case);
    let (c, class) = (case.space.counts, Class::Sijr);
    let lwork = syevd_lwork(1..=c.act, |k| gpu.syevd_lwork(k)).unwrap();
    let (device, pinned) = class_scratch(class, &c, Batch::Width(0), lwork).unwrap();
    let mut work = budget.device::<f64>(0, device.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let (h, hi, w, i) = (&mut host, &mut host_info, &mut work, &mut info);
    let (_, pm) = paired(&gpu, class, &inputs, Batch::Budget, 0.0, h, hi, w, i).unwrap();
    // The least λ_k + Δ, Δ = e_r − e_j − e_i summed as PC's finish sums it.
    let (ec, ev) = (
        &case.canonical.e_core[case.space.frozen..],
        &case.canonical.e_virt,
    );
    let mut least = f64::INFINITY;
    for &e_r in ev {
        for &e_j in ec {
            for &e_i in ec {
                let delta = e_r - e_j - e_i;
                for l in &pm.lambda[0] {
                    least = least.min(l + delta);
                }
            }
        }
    }
    for (shift, says) in [(-least, "at round-off"), (1e-9 - least, "beyond 1")] {
        let (h, hi, w, i) = (&mut host, &mut host_info, &mut work, &mut info);
        let at = Shift::Real(shift);
        let refused =
            shifted_class_energy(&gpu, class, &inputs, Batch::Budget, at, 0.0, h, hi, w, i)
                .expect_err("a pole or an intruder is refused");
        let message = refused.to_string();
        assert!(
            message.contains("Sijr") && message.contains(says),
            "the refusal at a shift of {shift:e} names Sijr and says {says:?}: {message}"
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_solve_past_its_sweeps_is_refused() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let case = Case::read("h2o_631g_cas44_random");
    let card = OnCard::new(&budget, &gpu, &case);
    let inputs = card.inputs(&case);
    let n = inputs.space.counts.act;
    let lwork = syevd_lwork(1..=largest(n), |k| gpu.syevd_lwork(k)).unwrap();
    let (device, pinned) = solve_scratch(&inputs.space, lwork).unwrap();
    let mut work = budget.device::<f64>(0, device);
    let mut host = Some(budget.pinned::<f64>(0, pinned));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let options = Options {
        max_iterations: 2,
        ..Options::default()
    };
    let refused = solve(
        &gpu,
        &inputs,
        (Shift::None, 0.0),
        &options,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
    .expect_err("two sweeps do not meet 1e-8");
    let message = refused.to_string();
    assert!(
        message.contains("after 2 sweeps"),
        "the refusal names the sweeps: {message}"
    );
}

/// `data` on GPU 0, at least one double.
// Stays: at least one double, where `testing::upload` gives an empty slice an empty buffer.
fn upload(budget: &Budget<'_>, gpu: &GpuResources, data: &[f64]) -> DeviceBuf<f64> {
    let mut d = budget.device::<f64>(0, data.len().max(1));
    let mut p = budget.pinned::<f64>(0, data.len().max(1));
    p[..data.len()].copy_from_slice(data);
    drop(gpu.stream().upload(&mut d, p).unwrap().sync().unwrap());
    d
}

#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "every coupling run with and without the 4-RDM, over one set of seeded amplitudes"
)]
fn couplings_never_read_the_4rdm() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let case = Case::read("h2o_631g_cas44_random");
    let card = OnCard::new(&budget, &gpu, &case);
    let full = card.inputs(&case);
    let without = Inputs { dm4f: None, ..full };
    let c = case.space.counts;
    let n = c.act;
    // Each class's raw basis (U = 1), and seeded amplitudes over it.
    let d = |class: Class| match class {
        Class::Sijrs => 1,
        Class::Sijr | Class::Srsi => n,
        Class::Srs | Class::Sij => n * n,
        Class::Sir => 2 * n * n,
        Class::Sr | Class::Si => n.pow(3),
    };
    let tuples = |class: Class| {
        let (i, a) = (c.core, c.virt);
        match class {
            Class::Si => i,
            Class::Sr => a,
            Class::Sir => a * i,
            Class::Srs => a * a,
            Class::Sij => i * i,
            Class::Sijr => a * i * i,
            Class::Srsi => a * a * i,
            Class::Sijrs => i * a * i * a,
        }
    };
    let eye = |k: usize| -> Vec<f64> {
        (0..k * k)
            .map(|x| f64::from(u8::from(x % (k + 1) == 0)))
            .collect()
    };
    let seeded = |k: usize, salt: usize| -> Vec<f64> {
        (0..k)
            .map(|x| ((x * 7919 + salt * 104_729) % 1000) as f64 / 1000.0 - 0.5)
            .collect()
    };
    let on = |class: Class| (upload(&budget, &gpu, &eye(d(class))), d(class) * d(class));
    let both = |run: &dyn Fn(&Inputs<'_>) -> Vec<f64>, what: &str| {
        let (a, b) = (run(&full), run(&without));
        assert_eq!(a, b, "{what} reads dm4f");
    };
    for (k, &(p, q)) in sigma_it::PAIRS.iter().enumerate() {
        let (up, uq) = (on(p), on(q));
        let mut h = budget.device::<f64>(0, sigma_it::factor_len((p, q), &c).unwrap());
        let mut work = budget.device::<f64>(0, sigma_it::scratch((p, q), &c).unwrap());
        let mut host = Some(budget.pinned::<f64>(0, n * n));
        let u = (part(&up.0, 0, up.1), part(&uq.0, 0, uq.1));
        let kept = (d(p), d(q));
        sigma_it::factor(&gpu, (p, q), &full, u, kept, &mut host, &mut h, &mut work).unwrap();
        for (to, from) in [(p, q), (q, p)] {
            let y = upload(&budget, &gpu, &seeded(tuples(from) * d(from), k));
            let run = |inputs: &Inputs<'_>| {
                let mut out = upload(&budget, &gpu, &vec![0.0; tuples(to) * d(to)]);
                let len = tuples(to) * d(to);
                let kept = (d(to), d(from));
                let y = part(&y, 0, tuples(from) * d(from));
                let mut work = budget.device::<f64>(0, sigma_it::scratch((p, q), &c).unwrap());
                sigma_it::sigma(
                    &gpu,
                    (to, from),
                    inputs,
                    &h,
                    kept,
                    &y,
                    &mut part_mut(&mut out, 0, len),
                    &mut work,
                )
                .unwrap();
                read(&budget, gpu.stream(), &part(&out, 0, len))
            };
            both(&run, &format!("σ_it {to:?} ← {from:?}"));
        }
    }
    for pair in [
        TaPair::SiSir,
        TaPair::SrSrs,
        TaPair::SijSijr,
        TaPair::SirSrsi,
        TaPair::SijrSijrs,
    ] {
        let (lo, hi) = pair.classes();
        let dl = d(lo);
        let mut s = budget.device::<f64>(0, dl * dl);
        let mut a = budget.device::<f64>(0, dl * dl);
        let mut work = budget.device::<f64>(0, block_scratch(lo, &c).unwrap().max(1));
        let mut host = Some(budget.pinned::<f64>(0, dl * dl));
        class_block(&gpu, lo, &full, &mut host, &mut s, &mut a, &mut work).unwrap();
        let (ul, uh) = (on(lo), on(hi));
        for (toward, from, to) in [(Toward::Lower, hi, lo), (Toward::Upper, lo, hi)] {
            let y = upload(&budget, &gpu, &seeded(tuples(from) * d(from), 3));
            let run = |inputs: &Inputs<'_>| {
                let len = tuples(to) * d(to);
                let mut out = upload(&budget, &gpu, &vec![0.0; len]);
                let need = sigma_ta_scratch(pair, &inputs.space, (dl, d(hi))).unwrap();
                let mut work = budget.device::<f64>(0, need);
                let (lower, upper) = ((&part(&ul.0, 0, ul.1), dl), (&part(&uh.0, 0, uh.1), d(hi)));
                let y = part(&y, 0, tuples(from) * d(from));
                sigma_ta(
                    &gpu,
                    inputs,
                    pair,
                    toward,
                    &s,
                    lower,
                    upper,
                    &y,
                    &mut part_mut(&mut out, 0, len),
                    &mut work,
                )
                .unwrap();
                read(&budget, gpu.stream(), &part(&out, 0, len))
            };
            both(&run, &format!("σ_ta {pair:?} {toward:?}"));
        }
    }
    for (small, big) in [
        (Class::Si, Class::Sijr),
        (Class::Sr, Class::Srsi),
        (Class::Sir, Class::Sijrs),
    ] {
        for (from, to) in [(small, big), (big, small)] {
            let (uf, ut) = (on(from), on(to));
            let y = upload(&budget, &gpu, &seeded(tuples(from) * d(from), 5));
            let run = |inputs: &Inputs<'_>| {
                let len = tuples(to) * d(to);
                let mut out = upload(&budget, &gpu, &vec![0.0; len]);
                let need = sigma_ia::sigma_scratch(&inputs.space, from, to).unwrap();
                let mut work = budget.device::<f64>(0, need.max(1));
                let y = part(&y, 0, tuples(from) * d(from));
                let (u_from, u_to) = (part(&uf.0, 0, uf.1), part(&ut.0, 0, ut.1));
                sigma_ia::sigma(
                    &gpu,
                    inputs,
                    (from, &u_from, &y),
                    (to, &u_to, &mut part_mut(&mut out, 0, len)),
                    &mut work,
                )
                .unwrap();
                read(&budget, gpu.stream(), &part(&out, 0, len))
            };
            both(&run, &format!("σ_ia {to:?} ← {from:?}"));
        }
    }
}
