//! The state-specific CASPT2 of `fb_mcscf::caspt2::state` on GPU 0
//! (tier 4; `docs/caspt2.md`, "The state-specific result", "The bars"),
//! from the oracle's committed `(h, B)` and CI vectors
//! (`caspt2_cases.json`, `caspt2_multistate.json`):
//!
//! - **Against the goldens**: water's converged CAS(2,2) and CAS(4,4),
//!   the CAS(4,4) with its O 1s frozen, and the CAS(4,4) over the RHF's
//!   orbitals (a CASCI), each unshifted, at the real and the imaginary
//!   shift and at the IPEA shift: E0 within 1e-10 (the Fock's rounding),
//!   E_shift and E2 within 1e-8 hartree, the coupled total's bar at a
//!   residual of 1e-10. The core and the virtuals are first turned by a
//!   seeded rotation within each, so the body's own canonicalization is
//!   what reaches the oracle's orbitals.
//! - **Roots together and alone**: each root of the skewed water SA-2
//!   run beside the other is the root run alone within 1e-10 hartree,
//!   the same arithmetic over the same root.
//! - **An active rotation**: at `ipea = 0` the CAS(2,2)'s total is
//!   unmoved within 1e-10 hartree by a rotation of its two active
//!   orbitals, the CI vector turned with them: two solves each to a
//!   residual of 1e-10, the error quadratic in it.
//! - **A refusal names its root**: a real shift that puts one root's
//!   least denominator at round-off, a pole, is refused naming that root.
//!
//! One run, the bars by that analysis (`docs/testing.md`, "Acceptance
//! criteria: one run, a bar from analysis").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_core_gpu::device::GpuResources;
use fb_mcscf::caspt2::{Shift, Space};

use crate::caspt2_fixture::{Case, Raw, state};

/// The goldens' cases.
const CASES: [&str; 4] = [
    "h2o_631g_cas22_casscf",
    "h2o_631g_cas44_casscf",
    "h2o_631g_cas44_casscf_fc",
    "h2o_631g_cas44_casci",
];
/// E0 against the oracle's.
const E0: f64 = 1e-10;
/// E_shift and E2 against the oracle's.
const TOTAL: f64 = 1e-8;
/// The solve's stop for the bars above.
const RESIDUAL: f64 = 1e-10;
/// A root alone against beside another, and the active rotation.
const SAME: f64 = 1e-10;

/// A seeded orthogonal W (`n_mo²` row-major) turning within the core and
/// within the virtuals, the active orbitals fixed: Gram–Schmidt over a
/// seeded block.
fn core_and_virtual_turn(space: &Space, seed: u64) -> Vec<f64> {
    let (m, nc, a) = (space.n_mo(), space.n_core(), space.counts.act);
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let mut w = vec![0.0; m * m];
    for k in nc..nc + a {
        w[k * m + k] = 1.0;
    }
    for (at, len) in [(0, nc), (nc + a, m - nc - a)] {
        // Columns of I + a seeded block, made orthonormal in turn.
        let mut columns: Vec<Vec<f64>> = (0..len)
            .map(|j| {
                (0..len)
                    .map(|i| f64::from(u8::from(i == j)) + next())
                    .collect()
            })
            .collect();
        for j in 0..len {
            let (done, rest) = columns.split_at_mut(j);
            let column = &mut rest[0];
            for k in done.iter() {
                let dot: f64 = column.iter().zip(k).map(|(x, y)| x * y).sum();
                column.iter_mut().zip(k).for_each(|(x, y)| *x -= dot * y);
            }
            let norm = columns[j].iter().map(|x| x * x).sum::<f64>().sqrt();
            columns[j].iter_mut().for_each(|x| *x /= norm);
        }
        for (j, column) in columns.iter().enumerate() {
            for (i, x) in column.iter().enumerate() {
                w[(at + i) * m + at + j] = *x;
            }
        }
    }
    w
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn state_specific_totals_match_the_goldens() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let case = Case::read(name);
        let raw = Raw::of(&case);
        let raw = raw.turned(&core_and_virtual_turn(&raw.space, 4714));
        let value = |key: &str| case.record["shifts"][key].as_f64().expect("a shift");
        for (key, shift, ipea) in [
            ("none", Shift::None, 0.0),
            ("real", Shift::new(value("real"), 0.0).unwrap(), 0.0),
            (
                "imaginary",
                Shift::new(0.0, value("imaginary")).unwrap(),
                0.0,
            ),
            ("ipea", Shift::None, value("ipea")),
        ] {
            let started = std::time::Instant::now();
            let got = state(&gpu, &raw, (shift, ipea), RESIDUAL)
                .unwrap_or_else(|e| panic!("{name} {key}: {e}"));
            let got = got[0];
            let want = &case.record["energies"][key];
            let of = |which: &str| want[which].as_f64().expect("a coupled total");
            println!(
                "{name} {key}: E0 {:.12} E_shift {:.12} E2 {:.12}, {} sweeps, residual {:.2e}, \
                 {:.2} s",
                got.e0,
                got.e_shift,
                got.e2,
                got.iterations,
                got.residual,
                started.elapsed().as_secs_f64()
            );
            let e_ref = raw.energies[0];
            for (what, got, want, bar) in [
                ("E0", got.e0, case.e0, E0),
                ("E_shift", got.e_shift, of("total"), TOTAL),
                ("E2", got.e2, of("corrected"), TOTAL),
                ("the total", got.total, e_ref + of("corrected"), TOTAL),
            ] {
                let miss = (got - want).abs();
                assert!(
                    miss <= bar,
                    "{name} {key}: {what} {got} is off the oracle's {want} by {miss:e}"
                );
            }
            let norm = 1.0 / got.weight - 1.0;
            let miss = (norm - of("norm")).abs();
            assert!(
                miss <= TOTAL,
                "{name} {key}: ⟨Ψ1|Ψ1⟩ {norm} is off the oracle's by {miss:e}"
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_root_together_is_the_root_alone() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let raw = Raw::multistate("caspt2_multistate.json", "h2o_skew_631g_cas44_sa2");
    let together = state(&gpu, &raw, (Shift::None, 0.0), RESIDUAL).unwrap();
    for (k, beside) in together.iter().enumerate() {
        let alone = state(&gpu, &raw.root(k), (Shift::None, 0.0), RESIDUAL).unwrap()[0];
        for (what, x, y) in [
            ("E0", beside.e0, alone.e0),
            ("E2", beside.e2, alone.e2),
            ("the total", beside.total, alone.total),
        ] {
            let miss = (x - y).abs();
            println!("root {k}: {what} {x:.12} beside, {y:.12} alone, |d| {miss:.1e}");
            assert!(
                miss <= SAME,
                "root {k}: {what} moves by {miss:e} beside the other"
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_active_rotation_leaves_the_energy() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let raw = Raw::of(&Case::read("h2o_631g_cas22_casscf"));
    let (m, nc) = (raw.space.n_mo(), raw.space.n_core());
    assert_eq!(raw.space.counts.act, 2, "two active orbitals");
    // W: a turn by θ of the two active orbitals; one electron of each spin
    // over two orbitals, so the CI matrix c[α][β] turns as Wᵀ c W.
    let (cos, sin) = (0.3_f64.cos(), 0.3_f64.sin());
    let mut w = vec![0.0; m * m];
    for k in 0..m {
        w[k * m + k] = 1.0;
    }
    let (t, u) = (nc, nc + 1);
    (w[t * m + t], w[t * m + u], w[u * m + t], w[u * m + u]) = (cos, -sin, sin, cos);
    let mut turned = raw.turned(&w);
    let small = [[cos, -sin], [sin, cos]];
    let c = &raw.ci;
    turned.ci = (0..4)
        .map(|k| {
            let (p, s) = (k / 2, k % 2);
            (0..2)
                .flat_map(|x| (0..2).map(move |y| (x, y)))
                .map(|(x, y)| small[x][p] * c[x * 2 + y] * small[y][s])
                .sum()
        })
        .collect();
    let plain = state(&gpu, &raw, (Shift::None, 0.0), RESIDUAL).unwrap()[0];
    let rotated = state(&gpu, &turned, (Shift::None, 0.0), RESIDUAL).unwrap()[0];
    for (what, x, y) in [
        ("E0", plain.e0, rotated.e0),
        ("the total", plain.total, rotated.total),
    ] {
        let miss = (x - y).abs();
        println!("{what}: {x:.12} against {y:.12} turned, |d| {miss:.1e}");
        assert!(
            miss <= SAME,
            "{what} moves by {miss:e} under an active rotation"
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_refusal_names_its_root() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let raw = Raw::multistate("caspt2_multistate.json", "h2o_skew_631g_cas44_sa2");
    let plain = state(&gpu, &raw, (Shift::None, 0.0), RESIDUAL).unwrap();
    let (k, least) = (plain.iter().enumerate())
        .map(|(k, r)| (k, r.least_denominator))
        .fold((0, f64::INFINITY), |l, x| if x.1 < l.1 { x } else { l });
    let other = plain[1 - k].least_denominator;
    assert!(
        other - least > 1e-3,
        "the roots' least denominators {least} and {other} are apart"
    );
    let refused = state(&gpu, &raw, (Shift::Real(-least), 0.0), RESIDUAL)
        .expect_err("a denominator at round-off is refused");
    let message = refused.to_string();
    println!("{message}");
    assert!(
        message.contains(&format!("caspt2 root {k}")),
        "the refusal names root {k}: {message}"
    );
}
