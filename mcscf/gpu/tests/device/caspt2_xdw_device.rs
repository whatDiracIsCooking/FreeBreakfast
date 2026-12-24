//! XDW's and RMS's H_eff on GPU 0 (tier 4; `docs/caspt2.md`, "The
//! multistate forms", "The bars"), at every case of
//! `caspt2_multistate.json`: the skewed water SA-2 at equal and dynamic
//! weights and with its O 1s frozen, and the LiH SA-3 at equal and dynamic
//! weights. U is `caspt2::rotation`'s of the oracle's F_IJ, H_ĨĨ the
//! diagonal of Uᵀ diag(E) U, ω `caspt2::xdw::weights`' at the form's ζ
//! (RMS's ∞), and each rotated state's frame the crate's: D_I by
//! `average_dm1` at ω's row, its Fock by `caspt2::fock` over the case's
//! `(h, B)`, the core and virtuals canonical by `caspt2::canonicalize`,
//! and h and B turned with them into `caspt2_fixture.rs`'s inputs. Each
//! state is solved in its own frame to a residual of 1e-10, and C_IJ is
//! `caspt2::couplings` over J̃'s.
//!
//! - **Against the oracle** (`water_xdw50_matches_the_oracle` and its
//!   five siblings, a molecule and a form each: XDW at ζ = 50 and 5, RMS):
//!   ω within 1e-8, H_ĨĨ's error bounded by the reference block's 1e-10
//!   and ω's slope 2 ζ |ΔH| by 30 at ζ = 50; RMS's ω the identity
//!   exactly. Each f_I against `fock_<form>` within 1e-8, the DF
//!   contraction's 1e-10 and ω's move through D (‖γ‖ ≤ 2). Unshifted, at
//!   the manifest's real and imaginary shifts and at its IPEA: the
//!   reference block against `h_ref` within 1e-10, and C (its diagonal the
//!   corrected E2), H_eff and its eigenvalues within 1e-8 hartree, the
//!   coupled solve's bar, as XMS's (`caspt2_heff_device.rs`); the
//!   eigenvectors within n 1e-8 over the least gap.
//! - **ζ = 0 is XMS** (`water_xdw_at_zeta_zero_is_xms` and its two
//!   siblings, a case each): at the three equal-weight cases, XMS (D the reference weights' average over the
//!   input roots) and XDW at ζ = 0 (every D_I the equal average over the
//!   rotated states) through this one path, every shift: H_eff and its
//!   eigenvalues within 1e-10 hartree, the same Fock to rounding, so the
//!   same solves.
//!
//! One run each, the bars by that analysis (`docs/testing.md`,
//! "Acceptance criteria: one run, a bar from analysis").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_ci::rdm::Parity;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core_gpu::budget::{Budget, DeviceBuf, DeviceScratch, Kind, Layout as Scratch};
use fb_core_gpu::device::{GpuResources, Stream, fast_tests, part, syevd_lwork};
use fb_mcscf::caspt2::xdw::weights;
use fb_mcscf::caspt2::{
    EffectiveHamiltonian, Inputs, Options, Shift, Solution, average_dm1, canonicalize,
    canonicalize_scratch, couplings, couplings_scratch, effective_hamiltonian, fock, fock_host_len,
    fock_scratch, rotation, solve, solve_scratch,
};

use crate::caspt2_fixture::{Case, OnCard, largest, ledger, read};
use crate::nevpt2_reference::npy;

/// Every multistate case of the oracle's, the water's first.
const CASES: [&str; 5] = [
    "h2o_skew_631g_cas44_sa2",
    "h2o_skew_631g_cas44_sa2_dw",
    "h2o_skew_631g_cas44_sa2_fc",
    "lih_631g_cas22_sa3",
    "lih_631g_cas22_sa3_dw",
];
/// The cases at equal reference weights.
const EQUAL: [&str; 3] = [
    "h2o_skew_631g_cas44_sa2",
    "h2o_skew_631g_cas44_sa2_fc",
    "lih_631g_cas22_sa3",
];
/// C_IJ, H_eff and its eigenvalues against the oracle's, hartree.
const HEFF: f64 = 1e-8;
/// The reference block against the oracle's.
const REFERENCE: f64 = 1e-10;
/// ω and each state's Fock against the oracle's.
const OMEGA: f64 = 1e-8;
/// XDW at ζ = 0 against XMS.
const ZETA0: f64 = 1e-10;
/// The residual each rotated state's solve stops at.
const RESIDUAL: f64 = 1e-10;

/// The multistate manifest.
fn manifest() -> serde_json::Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/caspt2/caspt2_multistate.json"
    );
    let text = std::fs::read_to_string(path).expect("the manifest");
    serde_json::from_str(&text).expect("the manifest")
}

/// A manifest array of numbers, nested lists flattened row by row.
fn numbers(v: &serde_json::Value) -> Vec<f64> {
    match v {
        serde_json::Value::Array(items) => items.iter().flat_map(numbers).collect(),
        x => vec![x.as_f64().expect("a number")],
    }
}

/// `data` uploaded into a device buffer.
fn device(budget: &Budget<'_>, stream: &Stream, data: &[f64]) -> DeviceBuf<f64> {
    let mut d = budget.device::<f64>(0, data.len());
    let mut p = budget.pinned::<f64>(0, data.len());
    p.copy_from_slice(data);
    drop(stream.upload(&mut d, p).unwrap().sync().unwrap());
    d
}

/// The device copy of `set` in `table` on GPU 0, synced.
fn strings<'a>(
    budget: &Budget<'_>,
    stream: &Stream,
    table: DeviceScratch<'a, u64>,
    set: &StringSet,
) -> DeviceStringSet<'a> {
    let mut copy = DeviceStringSet::new(table, set);
    let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(set));
    drop(copy.upload(stream, set, staging).unwrap().sync().unwrap());
    copy
}

/// The largest class basis over `n` active orbitals, at least 1.
fn largest_basis(n: usize) -> usize {
    n.pow(3).max(2 * n * n).max(1)
}

/// The coupled solve of `inputs` at `at`, stopping at [`RESIDUAL`].
fn solved(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    inputs: &Inputs<'_>,
    at: (Shift, f64),
) -> Solution {
    let n = inputs.space.counts.act;
    let lwork = syevd_lwork(1..=largest_basis(n), |k| gpu.syevd_lwork(k)).unwrap();
    let (device, pinned) = solve_scratch(&inputs.space, lwork).unwrap();
    let mut work = budget.device::<f64>(0, device.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let options = Options {
        tolerance: RESIDUAL,
        ..Options::default()
    };
    let got = solve(
        gpu,
        inputs,
        at,
        &options,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
    .unwrap();
    assert!(got.residual <= RESIDUAL, "a residual of {:e}", got.residual);
    got
}

/// The shifts of a case's record: `(key, shift, ipea)`.
fn runs(c: &serde_json::Value) -> [(&'static str, Shift, f64); 4] {
    let value = |key: &str| c["shifts"][key].as_f64().expect("a shift");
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

/// `n` states' γ (`n_act²` each) as [`fb_mcscf::caspt2::model_dm1`] lays
/// them, `[I][J]`, its off-diagonal pairs zero: what `average_dm1` reads.
fn pairs(gammas: &[&[f64]]) -> Vec<f64> {
    let (n, aa) = (gammas.len(), gammas[0].len());
    (0..n * n * aa)
        .map(|k| {
            let (ij, tu) = (k / aa, k % aa);
            if ij / n == ij % n {
                gammas[ij / n][tu]
            } else {
                0.0
            }
        })
        .collect()
}

/// One form's run: ω (XDW's, RMS's), each state's Fock before its
/// canonicalization (row-major), and H_eff and C at each shift.
struct Form {
    omega: Option<Vec<f64>>,
    focks: Vec<Vec<f64>>,
    out: Vec<(EffectiveHamiltonian, Vec<f64>)>,
}

/// The multistate H_eff of case `name` (record `c`) at `zeta`, XDW's
/// exponent (`f64::INFINITY` RMS's), or with none XMS, at each of `at`:
/// the module's path.
#[allow(clippy::too_many_lines, reason = "the module's path, in order")]
fn form(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (name, c): (&'static str, &serde_json::Value),
    zeta: Option<f64>,
    at: &[(&'static str, Shift, f64)],
) -> Form {
    let n = c["nroots"].as_u64().expect("nroots") as usize;
    let inputs_of = format!("caspt2/{}", c["inputs_of"].as_str().unwrap_or(name));
    // The input roots, root r at `r rows` in the npy's order.
    let ci = npy(&inputs_of, "ci");
    let rows = ci.len() / n;
    let input: Vec<f64> = (0..n * rows)
        .map(|k| ci[k / rows + n * (k % rows)])
        .collect();
    let (_, u) = rotation(&numbers(&c["model_fock"]), n).unwrap();
    let energies = numbers(&c["casscf_energies"]);
    let reference: Vec<f64> = (0..n * n)
        .map(|ij| {
            if ij / n == ij % n {
                energies[ij / n]
            } else {
                0.0
            }
        })
        .collect();
    let h_diag: Vec<f64> = (0..n)
        .map(|i| (0..n).map(|j| u[j * n + i].powi(2) * energies[j]).sum())
        .collect();
    let turned: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..rows)
                .map(|k| (0..n).map(|j| input[j * rows + k] * u[j * n + i]).sum())
                .collect()
        })
        .collect();
    let rotated: Vec<Case> = turned
        .iter()
        .map(|t| Case::rotated(name, c, t.clone()))
        .collect();
    let space = rotated[0].space;
    let (m, a) = (space.n_mo(), space.counts.act);

    // Each state's density: XMS's average at the reference's weights over
    // the input roots, or ω's row over the rotated states.
    let omega = zeta.map(|z| weights(&h_diag, z));
    let densities: Vec<Vec<f64>> = match &omega {
        None => {
            let roots: Vec<Case> = (0..n)
                .map(|r| Case::rotated(name, c, input[r * rows..(r + 1) * rows].to_vec()))
                .collect();
            let gammas: Vec<&[f64]> = roots.iter().map(Case::dm1).collect();
            let d = average_dm1(&pairs(&gammas), &numbers(&c["weights"]));
            (0..n).map(|_| d.clone()).collect()
        }
        Some(w) => {
            let gammas: Vec<&[f64]> = rotated.iter().map(Case::dm1).collect();
            let all = pairs(&gammas);
            (0..n)
                .map(|i| average_dm1(&all, &w[i * n..(i + 1) * n]))
                .collect()
        }
    };

    // Each state's frame: its Fock, canonical, h and B turned with it.
    let on = gpu.stream();
    let (h, b) = (
        device(budget, on, &npy(&inputs_of, "h1")),
        device(budget, on, &npy(&inputs_of, "b")),
    );
    let mut f = budget.device::<f64>(0, m * m);
    let mut scratch = budget.device::<f64>(0, fock_scratch(&space, m));
    let len = canonicalize_scratch(&space, m, |k| gpu.syevd_lwork(k)).unwrap();
    let mut work = budget.device::<f64>(0, len);
    let mut info = budget.device::<i32>(0, 2);
    let mut identity = vec![0.0; m * m];
    (0..m).for_each(|p| identity[p * (m + 1)] = 1.0);
    let mut focks = Vec::new();
    let frames: Vec<Case> = (0..n)
        .map(|i| {
            let host = budget.pinned::<f64>(0, fock_host_len(&space));
            let up = fock(
                gpu,
                &space,
                &h,
                &b,
                &densities[i],
                host,
                &mut f,
                &mut scratch,
            )
            .unwrap();
            drop(up.sync().unwrap());
            focks.push(read(budget, on, &f));
            let mut cmo = device(budget, on, &identity);
            let mut r = budget.device::<f64>(0, m * m);
            let mut out = budget.device::<f64>(0, m * m);
            let host = budget.pinned::<f64>(0, m * a.max(1));
            let host_info = budget.pinned::<i32>(0, 2);
            canonicalize(
                gpu, &space, m, &f, &mut cmo, &mut r, &mut out, &mut work, &mut info, host,
                host_info,
            )
            .unwrap();
            // Column-major from the canonicalization; row-major here.
            let r = read(budget, on, &r);
            let r: Vec<f64> = (0..m * m).map(|p| r[(p % m) * m + p / m]).collect();
            Case::framed(name, c, turned[i].clone(), read(budget, on, &out), &r)
        })
        .collect();

    let (alpha, beta) = (
        StringSet::new(a, frames[0].electrons.0).unwrap(),
        StringSet::new(a, frames[0].electrons.1).unwrap(),
    );
    let mut tables = Scratch::new();
    let spans = (
        tables.span(DeviceStringSet::staging_len(&alpha)),
        tables.span(DeviceStringSet::staging_len(&beta)),
    );
    let held = ledger();
    held.budget("tables")
        .scratch(0, Kind::Device, tables.bytes());
    held.finish(&["tables"], &[vec![]]).unwrap();
    let lease = held.lease("tables");
    let sets = (
        strings(budget, on, lease.device(0, spans.0), &alpha),
        strings(budget, on, lease.device(0, spans.1), &beta),
    );
    let cards: Vec<OnCard> = frames.iter().map(|t| OnCard::new(budget, gpu, t)).collect();
    let inputs: Vec<Inputs<'_>> = cards
        .iter()
        .zip(&frames)
        .map(|(card, t)| card.inputs(t))
        .collect();
    let vectors: Vec<DeviceBuf<f64>> = frames.iter().map(|t| device(budget, on, &t.ci)).collect();
    let dim = frames[0].ci.len();
    let lwork = syevd_lwork(1..=largest_basis(a), |k| gpu.syevd_lwork(k)).unwrap();
    let (len, pinned) = couplings_scratch(&space, dim, Parity::None, lwork).unwrap();
    let mut work = budget.device::<f64>(0, len.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let out = at
        .iter()
        .map(|&(key, shift, ipea)| {
            let started = std::time::Instant::now();
            let solutions: Vec<Solution> = inputs
                .iter()
                .map(|x| solved(budget, gpu, x, (shift, ipea)))
                .collect();
            let mut coupling = vec![0.0; n * n];
            for i in 0..n {
                coupling[i * n + i] = solutions[i].e2;
                // C_IJ over J̃'s frame, the ket's.
                for j in (0..n).filter(|&j| j != i) {
                    let ij = couplings(
                        gpu,
                        &inputs[j],
                        ((&sets.0, &sets.1), Parity::None),
                        (&part(&vectors[i], 0, dim), &part(&vectors[j], 0, dim)),
                        &solutions[j],
                        &mut host,
                        &mut host_info,
                        &mut work,
                        &mut info,
                    )
                    .unwrap_or_else(|e| panic!("{name} {key} ({i}, {j}): {e}"));
                    coupling[i * n + j] = ij.iter().sum();
                }
            }
            println!(
                "{name} {key}: {n} states and their couplings in {:.2} s",
                started.elapsed().as_secs_f64()
            );
            (effective_hamiltonian(&reference, &u, &coupling), coupling)
        })
        .collect();
    Form { omega, focks, out }
}

/// Slow ("Slow cases"): the gate runs the form at the LiH cases.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_xdw50_matches_the_oracle() {
    if fast_tests() {
        return;
    }
    matches_the_oracle(&CASES[..3], "xdw50");
}

/// Slow ("Slow cases"): the gate runs the form at the LiH cases.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_xdw5_matches_the_oracle() {
    if fast_tests() {
        return;
    }
    matches_the_oracle(&CASES[..3], "xdw5");
}

/// Slow ("Slow cases"): the gate runs the form at the LiH cases.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_rms_matches_the_oracle() {
    if fast_tests() {
        return;
    }
    matches_the_oracle(&CASES[..3], "rms");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn lih_xdw50_matches_the_oracle() {
    matches_the_oracle(&CASES[3..], "xdw50");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn lih_xdw5_matches_the_oracle() {
    matches_the_oracle(&CASES[3..], "xdw5");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn lih_rms_matches_the_oracle() {
    matches_the_oracle(&CASES[3..], "rms");
}

/// The module's "Against the oracle" check of form `key` over `cases`.
fn matches_the_oracle(cases: &[&'static str], key: &str) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let manifest = manifest();
    for &name in cases {
        let c = &manifest["cases"][name];
        let n = c["nroots"].as_u64().expect("nroots") as usize;
        let want = &c["forms"][key];
        let zeta = want["zeta"].as_f64().unwrap_or(f64::INFINITY);
        let at = runs(c);
        let got = form(&budget, &gpu, (name, c), Some(zeta), &at);

        let omega = got.omega.as_ref().expect("ω");
        let oracle = numbers(&want["omega"]);
        let miss = largest(omega, &oracle);
        println!("{name} {key}: ω off the oracle's by {miss:.2e}");
        if zeta.is_infinite() {
            assert_eq!(omega, &oracle, "{name}: RMS's ω is not the identity");
        }
        assert!(
            miss <= OMEGA,
            "{name} {key}: ω off the oracle's by {miss:e}"
        );
        // fock_<form> is (root, p, q) in Fortran order.
        let all = npy(&format!("caspt2/{name}"), &format!("fock_{key}"));
        for (i, f) in got.focks.iter().enumerate() {
            let m = f.len().isqrt();
            let oracle: Vec<f64> = (0..m * m)
                .map(|pq| all[i + n * (pq % m * m + pq / m)])
                .collect();
            let miss = largest(f, &oracle);
            assert!(
                miss <= OMEGA,
                "{name} {key}: state {i}'s Fock off the oracle's by {miss:e}"
            );
        }

        for ((shift, ..), (heff, coupling)) in at.iter().zip(&got.out) {
            let want = &want["shifts"][shift];
            let miss = largest(&heff.reference, &numbers(&c["forms"][key]["h_ref"]));
            assert!(
                miss <= REFERENCE,
                "{name} {key} {shift}: ⟨Ĩ|H|J̃⟩ off by {miss:e}"
            );
            // The oracle's C_II is E_shift; its H_eff's diagonal, and C's
            // here, the corrected E2.
            let states = want["states"].as_array().expect("the states");
            let mut c_ij = numbers(&want["coupling"]);
            for (i, state) in states.iter().enumerate() {
                c_ij[i * n + i] = state["corrected"].as_f64().expect("a corrected E2");
            }
            for (what, got, want) in [
                ("C", coupling, c_ij),
                ("H_eff", &heff.heff, numbers(&want["heff"])),
                (
                    "H_eff's eigenvalues",
                    &heff.energies,
                    numbers(&want["energies"]),
                ),
            ] {
                let miss = largest(got, &want);
                println!("{name} {key} {shift}: {what} off the oracle's by {miss:.2e}");
                assert!(
                    miss <= HEFF,
                    "{name} {key} {shift}: {what} off the oracle's by {miss:e}"
                );
            }
            // An eigenvector moves by at most ‖δH‖ over its gap.
            let gap = (heff.energies.windows(2))
                .map(|w| w[1] - w[0])
                .fold(f64::INFINITY, f64::min);
            let bar = n as f64 * HEFF / gap;
            for (what, got, field) in [
                ("vectors", &heff.vectors, "vectors"),
                (
                    "vectors over the input roots",
                    &heff.original,
                    "vectors_original",
                ),
            ] {
                let miss = largest(got, &numbers(&want[field]));
                assert!(
                    miss <= bar,
                    "{name} {key} {shift}: H_eff's {what} off the oracle's by {miss:e}, over {bar:e}"
                );
            }
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_xdw_at_zeta_zero_is_xms() {
    zeta_zero_is_xms(EQUAL[0]);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn frozen_water_xdw_at_zeta_zero_is_xms() {
    zeta_zero_is_xms(EQUAL[1]);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn lih_xdw_at_zeta_zero_is_xms() {
    zeta_zero_is_xms(EQUAL[2]);
}

/// The module's "ζ = 0 is XMS" check at case `name`.
fn zeta_zero_is_xms(name: &'static str) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let manifest = manifest();
    let c = &manifest["cases"][name];
    let at = runs(c);
    let xms = form(&budget, &gpu, (name, c), None, &at);
    let xdw = form(&budget, &gpu, (name, c), Some(0.0), &at);
    for ((shift, ..), ((x, _), (d, _))) in at.iter().zip(xms.out.iter().zip(&xdw.out)) {
        for (what, x, d) in [
            ("H_eff", &x.heff, &d.heff),
            ("H_eff's eigenvalues", &x.energies, &d.energies),
        ] {
            let miss = largest(x, d);
            println!("{name} {shift}: XDW at ζ = 0 off XMS's {what} by {miss:.2e}");
            assert!(
                miss <= ZETA0,
                "{name} {shift}: XDW at ζ = 0 off XMS's {what} by {miss:e}"
            );
        }
    }
}
