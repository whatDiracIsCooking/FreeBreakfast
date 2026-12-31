//! `fb_mrpt::caspt2::adjoint`'s forward half on GPU 0 (tier 4;
//! `docs/caspt2_gradient.md`, "The functional"), over the oracle's
//! committed `(h, B)` and CI vectors (`caspt2_cases.json`):
//!
//! - **At canonical orbitals it is the energy**: E0, E_shift and E2 are
//!   `fb_mrpt::caspt2::state`'s within 1e-10 hartree, unshifted and at each
//!   shift, all-electron and with the O 1s frozen, over a CASSCF's, a
//!   CASCI's and a seeded random vector, whose f_ia is not small. The
//!   oracle's f_ij and f_ab are within 1e-14 of diagonal, so the state's
//!   canonicalization turns nothing.
//! - **Off them it is the page's function**: with the core (the frozen
//!   orbital among it) and the virtuals each turned by a seeded rotation,
//!   E2 is within 1e-10 of the coupled solve over arrays the host builds
//!   by the page's formulas at the same orbitals, ε the diagonal of the
//!   oracle's f turned and its f_ij and f_ab zeroed off it, so a reader of
//!   either in the functional's f would show; and it is not the canonical
//!   energy.
//! - **An active rotation there leaves it**: E2 of the CAS(2,2) is unmoved
//!   within 1e-10 by a turn of the active orbitals and the CI vector.
//!
//! - **Over a state average it is XMS's H_eff** ("The multistate
//!   functional"): over the multistate goldens' inputs
//!   (`caspt2_multistate.json`) H_eff, the nuclear repulsion added to its
//!   diagonal, and its eigenvalues are `fb_mrpt::caspt2::multistate`'s
//!   within 1e-10 hartree at each shift and set of weights, which reads
//!   diag(E) where the functional builds R; and E\[W\] at W = u_K u_Kᵀ is
//!   eigenvalue K.
//! - **At equal weights, turning the input roots leaves it**, off canonical
//!   orbitals: φ, H_eff up to its states' signs and its eigenvalues are
//!   within 1e-10 of the unturned roots', where R is far from diagonal.
//!
//! - **XDW and RMS, each state's own Fock and frame** ("XDW and RMS"): at
//!   the states' canonical frames H_eff and its eigenvalues are
//!   `multistate`'s at ζ = 50 and RMS within 1e-10. At ζ = 0 and equal
//!   weights they are XMS's: at the canonical frames, and at frames all one
//!   seeded turn those of XMS over `(h, B)` turned by it, far from the
//!   canonical value, so a frame read as another or not at all would show.
//!
//! Each compares two solves stopped at a residual r of 1e-10, whose energy
//! is off by r²/D, under 1e-19 at the least denominator here, so 1e-10 is
//! the rounding of two orders of one sum, the Fock's bar (`docs/testing.md`,
//! "Acceptance criteria: one run, a bar from analysis"). A coupling is
//! first order in the ket's residual, r times an amplitude's norm over D,
//! under 1e-10 too; R's sums are of 90 hartree at most, whose rounding is
//! under 1e-12.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_ci::rdm::Parity;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::testing::{fast_tests, max_abs_diff};
use fb_core_gpu::budget::{Budget, Kind, Layout as Scratch};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part};
use fb_mrpt::caspt2::adjoint::{
    Dynamic, Ends, Frames, Functional, Point, XmsEnergy, energy, xdw_energy, xms_energy,
};
use fb_mrpt::caspt2::{Options, Shift, Solution, Space};

use crate::caspt2_fixture::{
    Case, OnCard, Raw, core_and_virtual_turn, device, ledger, manifest_of, numbers, runs, solved,
    state, strings,
};
use crate::caspt2_multistate_device::run_at;
use crate::nevpt2_reference::npy;

/// E0, E_shift and E2 against another order of the same sums.
const SAME: f64 = 1e-10;
/// Every solve's stop.
const RESIDUAL: f64 = 1e-10;
/// The multistate goldens' manifest.
const MULTISTATE: &str = "caspt2_multistate.json";
/// The shifts the gate runs XDW and RMS at.
const GATE: [&str; 2] = ["none", "imaginary"];
/// The seed of the core's and the virtuals' turn.
const TURN: u64 = 7241;

/// What the functional gives at a point: E0 and the solve.
struct Value {
    e0: f64,
    solution: Solution,
}

/// `call` at `raw`'s `(h, B)` and roots on the card, at `shift`.
pub(crate) fn at_raw<T>(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    raw: &Raw,
    shift: Shift,
    call: impl FnOnce(&Functional, &Point<'_>) -> T,
) -> T {
    let stream = gpu.stream();
    let a = raw.space.counts.act;
    let sets = [raw.electrons.0, raw.electrons.1].map(|k| StringSet::new(a, k).unwrap());
    let mut at = Scratch::new();
    let spans = (sets.each_ref()).map(|set| at.span(DeviceStringSet::staging_len(set)));
    let tables = ledger();
    tables.budget("tables").scratch(0, Kind::Device, at.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let [on_alpha, on_beta] = spans.map(|span| lease.device(0, span));
    let alpha = strings(budget, stream, on_alpha, &sets[0]);
    let beta = strings(budget, stream, on_beta, &sets[1]);
    let [h, b, c] = [&raw.h, &raw.b, &raw.ci].map(|x| device(budget, stream, x));
    let f = Functional {
        space: raw.space,
        shift,
    };
    let point = Point {
        h: part(&h, 0, h.len()),
        b: part(&b, 0, b.len()),
        vectors: part(&c, 0, raw.ci.len()),
        parity: Parity::None,
        alpha: &alpha,
        beta: &beta,
    };
    let out = call(&f, &point);
    stream.sync().unwrap();
    out
}

/// Every solve's options: a stop at [`RESIDUAL`].
fn options() -> Options {
    Options {
        tolerance: RESIDUAL,
        ..Options::default()
    }
}

/// `energy` at `raw`'s `(h, B)` and its one root, at `shift`.
fn functional(budget: &Budget<'_>, gpu: &GpuResources, raw: &Raw, shift: Shift) -> Value {
    at_raw(budget, gpu, raw, shift, |f, point| {
        let n_det = raw.ci.len();
        let (len, pinned) = (f.energy_scratch(n_det, n_det, |k| gpu.syevd_lwork(k))).unwrap();
        let mut arrays = budget.device::<f64>(0, f.arrays_len());
        let ends = Ends {
            host: &mut Some(budget.pinned::<f64>(0, pinned)),
            host_info: &mut Some(budget.pinned::<i32>(0, 1)),
            scratch: &mut budget.device::<f64>(0, len),
            info: &mut budget.device::<i32>(0, 1),
        };
        let (solution, built) = energy(gpu, f, point, &options(), &mut arrays, ends).unwrap();
        let e0 = built.inputs().e0;
        Value { e0, solution }
    })
}

/// `xms_energy` at `raw`'s `(h, B)` and roots, at `weights` and `shift`.
fn averaged(gpu: &GpuResources, raw: &Raw, weights: &[f64], shift: Shift) -> XmsEnergy {
    let ledger = ledger();
    let budget = &ledger.budget("t");
    at_raw(budget, gpu, raw, shift, |f, point| {
        let n = weights.len();
        let n_det = raw.ci.len() / n;
        let (len, pinned) = (f.xms_scratch(n, n_det, n_det, |k| gpu.syevd_lwork(k))).unwrap();
        let mut arrays = budget.device::<f64>(0, f.xms_arrays_len(n, n_det));
        let ends = Ends {
            host: &mut Some(budget.pinned::<f64>(0, pinned)),
            host_info: &mut Some(budget.pinned::<i32>(0, 1)),
            scratch: &mut budget.device::<f64>(0, len),
            info: &mut budget.device::<i32>(0, 1),
        };
        xms_energy(gpu, f, point, weights, &options(), &mut arrays, ends).unwrap()
    })
}

/// The oracle's f of `case` in the orbitals `w` makes of its own, zero at
/// (p, q) both core or both virtual and p ≠ q.
fn turned_fock(case: &Case, w: &[f64]) -> Vec<f64> {
    let (m, nc) = (case.space.n_mo(), case.space.n_core());
    let v0 = nc + case.space.counts.act;
    let f = npy(&case.dir, "fock");
    let element = |p: usize, q: usize| -> f64 {
        (0..m * m)
            .map(|rs| w[(rs / m) * m + p] * f[rs] * w[(rs % m) * m + q])
            .sum()
    };
    let unread = |p: usize, q: usize| p != q && ((p < nc && q < nc) || (p >= v0 && q >= v0));
    (0..m * m)
        .map(|pq| (pq / m, pq % m))
        .map(|(p, q)| if unread(p, q) { 0.0 } else { element(p, q) })
        .collect()
}

/// The turn off the canonical point in `space`.
fn turn(space: &Space) -> Vec<f64> {
    core_and_virtual_turn(space, TURN)
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_canonical_orbitals_two_active_the_functional_is_the_states_energy() {
    is_the_states_energy(&["h2o_631g_cas22_casscf", "h2o_631g_cas22_random"]);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_canonical_orbitals_four_active_the_functional_is_the_states_energy() {
    is_the_states_energy(&[
        "h2o_631g_cas44_casscf",
        "h2o_631g_cas44_casci",
        "h2o_631g_cas44_random",
        "h2o_631g_cas44_casscf_fc",
    ]);
}

/// The functional against the state's energy at each of `cases`' shifts.
fn is_the_states_energy(cases: &[&'static str]) {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for &name in cases {
        let case = Case::read(name);
        let raw = Raw::of(&case);
        for (key, shift, ipea) in runs(&case.record) {
            if ipea != 0.0 {
                continue;
            }
            let want = state(&gpu, &raw, (shift, ipea), RESIDUAL).unwrap()[0];
            let ledger = ledger();
            let started = std::time::Instant::now();
            let got = functional(&ledger.budget("t"), &gpu, &raw, shift);
            let seconds = started.elapsed().as_secs_f64();
            let solution = &got.solution;
            println!(
                "{name} {key}: residual {:.1e}, least denominator {:.2}, {seconds:.3} s",
                solution.residual, solution.least_denominator
            );
            assert!(solution.residual <= 2.0 * RESIDUAL, "{name} {key}: stopped");
            for (what, x, y) in [
                ("E0", got.e0, want.e0),
                ("E_shift", solution.e_shift, want.e_shift),
                ("E2", solution.e2, want.e2),
            ] {
                let miss = (x - y).abs();
                println!("{name} {key}: {what} {x:.12}, |d| {miss:.1e}");
                assert!(
                    miss <= SAME,
                    "{name} {key}: {what} {x} is off the state's {y} by {miss:e}"
                );
            }
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn off_canonical_orbitals_it_is_the_function_of_the_page() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in ["h2o_631g_cas22_random", "h2o_631g_cas44_casscf_fc"] {
        let case = Case::read(name);
        let raw = Raw::of(&case);
        let w = turn(&raw.space);
        // The host's arrays at the turned orbitals, the CI vector the same.
        let from = case.record["inputs_of"].as_str().unwrap_or(name);
        let ci = npy(&format!("caspt2/{from}"), "ci");
        let there = Case::framed(name, &case.record, ci, turned_fock(&case, &w), &w);
        for (key, shift, ipea) in runs(&case.record) {
            if ipea != 0.0 {
                continue;
            }
            let ledger = ledger();
            let budget = ledger.budget("t");
            let on = OnCard::new(&budget, &gpu, &there);
            let want = solved(&budget, &gpu, &on.inputs(&there), (shift, 0.0), RESIDUAL);
            let got = functional(&budget, &gpu, &raw.turned(&w), shift);
            let canonical = functional(&budget, &gpu, &raw, shift).solution.e2;
            let miss = (got.solution.e2 - want.e2).abs();
            let moved = (got.solution.e2 - canonical).abs();
            println!(
                "{name} {key}: E2 {:.12}, |d| {miss:.1e} of the host's, {moved:.1e} off canonical",
                got.solution.e2
            );
            assert!(
                miss <= SAME,
                "{name} {key}: off the page's function by {miss:e}"
            );
            assert!((got.e0 - there.e0).abs() <= SAME, "{name} {key}: E0");
            assert!(
                moved > 1e4 * SAME,
                "{name} {key}: the turn moves the functional, {moved:e}"
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_active_rotation_leaves_the_functional_off_canonical_orbitals() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let case = Case::read("h2o_631g_cas22_random");
    let raw = Raw::of(&case);
    let raw = raw.turned(&turn(&raw.space));
    let turned = raw.active_turn(0.3);
    for (key, shift, ipea) in runs(&case.record) {
        if ipea != 0.0 {
            continue;
        }
        let ledger = ledger();
        let budget = ledger.budget("t");
        let plain = functional(&budget, &gpu, &raw, shift);
        let rotated = functional(&budget, &gpu, &turned, shift);
        for (what, x, y) in [
            ("E0", plain.e0, rotated.e0),
            ("E2", plain.solution.e2, rotated.solution.e2),
        ] {
            let miss = (x - y).abs();
            println!("{key}: {what} {x:.12} against {y:.12} turned, |d| {miss:.1e}");
            assert!(
                miss <= SAME,
                "{key}: {what} moves by {miss:e} under an active rotation"
            );
        }
    }
}

/// Every multistate case's shifts, at `cases`: H_eff, its eigenvalues and
/// E[W] at each eigenvector against `multistate`'s.
fn is_the_multistate_energy(cases: &[&str]) {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for &name in cases {
        let record = &manifest_of(MULTISTATE)["cases"][name];
        let raw = Raw::multistate(MULTISTATE, name);
        let (weights, n) = (numbers(&record["weights"]), raw.energies.len());
        let e_nuc = record["e_nuc"].as_f64().unwrap();
        for (key, shift, ipea) in runs(record) {
            if ipea != 0.0 {
                continue;
            }
            let want = run_at(&gpu, &raw, (&weights, None), (shift, 0.0)).heff;
            let started = std::time::Instant::now();
            let got = averaged(&gpu, &raw, &weights, shift);
            let seconds = started.elapsed().as_secs_f64();
            // The repulsion on H_eff's diagonal.
            let total: Vec<f64> = (0..n * n)
                .map(|ij| got.heff.heff[ij] + if ij % (n + 1) == 0 { e_nuc } else { 0.0 })
                .collect();
            let energies: Vec<f64> = got.heff.energies.iter().map(|e| e + e_nuc).collect();
            let at_eigenvectors: Vec<f64> = (0..n)
                .map(|k| {
                    let v = |i: usize| got.heff.vectors[i * n + k];
                    let w: Vec<f64> = (0..n * n).map(|ij| v(ij / n) * v(ij % n)).collect();
                    got.value(&w) + e_nuc
                })
                .collect();
            for (what, x, y) in [
                ("H_eff", &total, &want.heff),
                ("the eigenvalues", &energies, &want.energies),
                ("E[u u^T]", &at_eigenvectors, &want.energies),
            ] {
                let miss = max_abs_diff(x, y);
                println!("{name} {key}: {what} off by {miss:.1e}, {seconds:.3} s");
                assert!(miss <= SAME, "{name} {key}: {what} is off by {miss:e}");
            }
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_canonical_orbitals_lih_xms_is_the_multistate_energy() {
    is_the_multistate_energy(&["lih_631g_cas22_sa3", "lih_631g_cas22_sa3_dw"]);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_canonical_orbitals_water_xms_is_the_multistate_energy() {
    is_the_multistate_energy(&["h2o_skew_631g_cas44_sa2", "h2o_skew_631g_cas44_sa2_dw"]);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_canonical_orbitals_frozen_water_xms_is_the_multistate_energy() {
    is_the_multistate_energy(&["h2o_skew_631g_cas44_sa2_fc"]);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_equal_weights_a_turn_of_the_roots_leaves_xms_off_canonical_orbitals() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let name = "lih_631g_cas22_sa3";
    let record = &manifest_of(MULTISTATE)["cases"][name];
    let there = || {
        let raw = Raw::multistate(MULTISTATE, name);
        raw.turned(&turn(&raw.space))
    };
    let (raw, mut turned) = (there(), there());
    let n = raw.energies.len();
    let n_det = raw.ci.len() / n;
    // Roots 0 and 1 turned by 0.4, then 1 and 2.
    let (c, s) = (0.4_f64.cos(), 0.4_f64.sin());
    for r in 0..n - 1 {
        for k in 0..n_det {
            let (x, y) = (turned.ci[r * n_det + k], turned.ci[(r + 1) * n_det + k]);
            turned.ci[r * n_det + k] = c * x - s * y;
            turned.ci[(r + 1) * n_det + k] = s * x + c * y;
        }
    }
    let weights = numbers(&record["weights"]);
    let sizes = |x: &[f64]| x.iter().map(|x| x.abs()).collect::<Vec<_>>();
    for (key, shift, ipea) in runs(record) {
        if ipea != 0.0 {
            continue;
        }
        let plain = averaged(&gpu, &raw, &weights, shift);
        let got = averaged(&gpu, &turned, &weights, shift);
        let far = max_abs_diff(&plain.rotation, &got.rotation);
        assert!(far > 0.1, "{key}: the roots' turn turns U, {far:e}");
        for (what, x, y) in [
            ("phi", got.model.clone(), plain.model.clone()),
            (
                "|H_eff|",
                sizes(&got.unsymmetrized),
                sizes(&plain.unsymmetrized),
            ),
            (
                "the eigenvalues",
                got.heff.energies.clone(),
                plain.heff.energies.clone(),
            ),
        ] {
            let miss = max_abs_diff(&x, &y);
            println!("{key}: {what} moves by {miss:.1e}");
            assert!(miss <= SAME, "{key}: {what} moves by {miss:e}");
        }
    }
}

/// `xdw_energy` at `raw`'s `(h, B)` and roots, at `weights`, `zeta` and
/// `shift`: the states' frames all `frame`, row-major with the frame's
/// orbitals its columns, or each state's canonical one with none.
fn dynamic(
    gpu: &GpuResources,
    raw: &Raw,
    weights: &[f64],
    zeta: f64,
    frame: Option<&[f64]>,
    shift: Shift,
) -> XmsEnergy {
    let ledger = ledger();
    let budget = &ledger.budget("t");
    at_raw(budget, gpu, raw, shift, |f, point| {
        let (n, m) = (weights.len(), raw.space.n_mo());
        let n_det = raw.ci.len() / n;
        // Column-major, one a state.
        let given = frame.map(|w| {
            let frames: Vec<f64> = (0..n * m * m)
                .map(|k| w[(k % m) * m + (k % (m * m)) / m])
                .collect();
            device(budget, gpu.stream(), &frames)
        });
        let frames =
            (given.as_ref()).map_or(Frames::Canonical, |r| Frames::Fixed(part(r, 0, r.len())));
        let (len, pinned) = (f.xdw_scratch(n, n_det, n_det, |k| gpu.syevd_lwork(k))).unwrap();
        let mut arrays = budget.device::<f64>(0, f.xdw_arrays_len(n, n_det));
        let ends = Ends {
            host: &mut Some(budget.pinned::<f64>(0, pinned)),
            host_info: &mut Some(budget.pinned::<i32>(0, 2)),
            scratch: &mut budget.device::<f64>(0, len),
            info: &mut budget.device::<i32>(0, 2),
        };
        let form = Dynamic {
            weights,
            zeta,
            frames,
        };
        let (_, got) = xdw_energy(gpu, f, point, form, &options(), &mut arrays, ends).unwrap();
        got
    })
}

/// XDW at ζ = 50 and RMS at `cases` and the shifts `keys` against
/// `multistate`'s.
fn each_states_own_fock_is_the_multistate_energy(cases: &[&str], keys: &[&str]) {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for &name in cases {
        let record = &manifest_of(MULTISTATE)["cases"][name];
        let raw = Raw::multistate(MULTISTATE, name);
        let (weights, n) = (numbers(&record["weights"]), raw.energies.len());
        let e_nuc = record["e_nuc"].as_f64().unwrap();
        for (form, zeta) in [("XDW", 50.0), ("RMS", f64::INFINITY)] {
            for (key, shift, ipea) in runs(record) {
                if ipea != 0.0 || !keys.contains(&key) {
                    continue;
                }
                let want = run_at(&gpu, &raw, (&weights, Some(zeta)), (shift, 0.0)).heff;
                let started = std::time::Instant::now();
                let got = dynamic(&gpu, &raw, &weights, zeta, None, shift).heff;
                let seconds = started.elapsed().as_secs_f64();
                let total: Vec<f64> = (0..n * n)
                    .map(|ij| got.heff[ij] + if ij % (n + 1) == 0 { e_nuc } else { 0.0 })
                    .collect();
                let energies: Vec<f64> = got.energies.iter().map(|e| e + e_nuc).collect();
                for (what, x, y) in [
                    ("H_eff", &total, &want.heff),
                    ("the eigenvalues", &energies, &want.energies),
                ] {
                    let miss = max_abs_diff(x, y);
                    println!("{name} {form} {key}: {what} off by {miss:.1e}, {seconds:.3} s");
                    assert!(
                        miss <= SAME,
                        "{name} {form} {key}: {what} is off by {miss:e}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_canonical_frames_lih_xdw_and_rms_are_the_multistate_energies() {
    each_states_own_fock_is_the_multistate_energy(&["lih_631g_cas22_sa3_dw"], &GATE);
}

/// Slow (`docs/testing.md`, "Slow cases"): the same forms at every case and
/// shift;
/// `at_canonical_frames_lih_xdw_and_rms_are_the_multistate_energies` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_canonical_frames_every_xdw_and_rms_is_the_multistate_energy() {
    if fast_tests() {
        return;
    }
    each_states_own_fock_is_the_multistate_energy(
        &[
            "lih_631g_cas22_sa3",
            "lih_631g_cas22_sa3_dw",
            "h2o_skew_631g_cas44_sa2",
            "h2o_skew_631g_cas44_sa2_dw",
            "h2o_skew_631g_cas44_sa2_fc",
        ],
        &["none", "real", "imaginary"],
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_zeta_zero_and_equal_weights_xdw_is_xms_in_any_frame() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let name = "lih_631g_cas22_sa3";
    let record = &manifest_of(MULTISTATE)["cases"][name];
    let raw = Raw::multistate(MULTISTATE, name);
    let weights = numbers(&record["weights"]);
    let w = turn(&raw.space);
    let turned = raw.turned(&w);
    for (key, shift, ipea) in runs(record) {
        if ipea != 0.0 || !GATE.contains(&key) {
            continue;
        }
        let canonical = averaged(&gpu, &raw, &weights, shift);
        let there = averaged(&gpu, &turned, &weights, shift);
        let moved = max_abs_diff(&canonical.heff.energies, &there.heff.energies);
        assert!(moved > 1e4 * SAME, "{key}: the turn moves XMS, {moved:e}");
        for (what, frame, want) in [
            ("canonical frames", None, &canonical),
            ("turned frames", Some(&w[..]), &there),
        ] {
            let got = dynamic(&gpu, &raw, &weights, 0.0, frame, shift);
            for (of, x, y) in [
                ("H_eff", &got.unsymmetrized, &want.unsymmetrized),
                ("the eigenvalues", &got.heff.energies, &want.heff.energies),
            ] {
                let miss = max_abs_diff(x, y);
                println!("{key}, {what}: {of} off XMS's by {miss:.1e}, {moved:.1e} moved");
                assert!(miss <= SAME, "{key}, {what}: {of} is off by {miss:e}");
            }
        }
    }
}
