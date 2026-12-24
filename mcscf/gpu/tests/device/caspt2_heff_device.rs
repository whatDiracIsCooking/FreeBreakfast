//! XMS's couplings and H_eff on GPU 0 (tier 4; `docs/caspt2.md`, "The
//! multistate forms", "The bars"), at every case of
//! `caspt2_multistate.json`: the skewed water SA-2 at equal and dynamic
//! weights and with its O 1s frozen, and the LiH SA-3 at equal and dynamic
//! weights, each rotated state's inputs `caspt2_fixture.rs`'s over the
//! oracle's XMS Fock and `(h, B)`, U `caspt2::rotation`'s of the oracle's
//! F_IJ.
//!
//! - **H_eff** (`water_heff_matches_the_oracle`,
//!   `lih_heff_matches_the_oracle`): unshifted, at the manifest's
//!   real and imaginary shifts and at its IPEA, each rotated state solved
//!   to a residual of 1e-10, every C_IJ (`caspt2::couplings`, each ordered
//!   pair over the one XMS frame; its diagonal
//!   the state's corrected E2, the oracle's `corrected`, where the
//!   oracle's C_II is E_shift), every element of H_eff and its eigenvalues
//!   against the oracle's within 1e-8 hartree, the coupled solve's bar:
//!   C_IJ is linear in J̃'s amplitudes, whose error is the residual's over
//!   the kept range's conditioning, as the coupled total's. The reference
//!   block Uᵀ diag(E) U against `h_ref` within 1e-10, one rotation's
//!   rounding on energies of 1e2. Its eigenvectors, over the rotated
//!   and over the input roots, within n 1e-8 over the least gap, the
//!   first-order move of a vector under an error of H_eff.
//! - **The input roots rotated** (`heff_is_invariant_to_a_rotation_of_the_roots`):
//!   the roots turned by a seeded rotation Q, the Fock held (F_IJ and R
//!   become Qᵀ F Q and Qᵀ diag(E) Q), unshifted: H_eff's eigenvalues
//!   against the unrotated within 1e-8 hartree. The rotated states are the
//!   same up to sign, so only the solves' residuals move them.
//! - **One state** (`one_state_is_the_state_specific_total`): one root of
//!   `caspt2_cases.json`'s CAS(4,4) through the multistate path, its U
//!   `rotation`'s of its one-root F and H_eff by
//!   `caspt2::effective_hamiltonian`, against E_ref + E2 of its solve
//!   within 1e-12 hartree: the 1 × 1 path adds one sum.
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
use fb_mcscf::caspt2::{
    EffectiveHamiltonian, Inputs, Options, Shift, Solution, couplings, couplings_scratch,
    effective_hamiltonian, model_fock, rotation, solve, solve_scratch,
};

use crate::caspt2_fixture::{Case, OnCard, largest, ledger};
use crate::nevpt2_reference::npy;

/// Every multistate case of the oracle's.
const CASES: [&str; 5] = [
    "h2o_skew_631g_cas44_sa2",
    "h2o_skew_631g_cas44_sa2_dw",
    "h2o_skew_631g_cas44_sa2_fc",
    "lih_631g_cas22_sa3",
    "lih_631g_cas22_sa3_dw",
];
/// C_IJ, H_eff and its eigenvalues against the oracle's, hartree.
const HEFF: f64 = 1e-8;
/// The reference block and U against the oracle's.
const REFERENCE: f64 = 1e-10;
/// The residual each rotated state's solve stops at.
const RESIDUAL: f64 = 1e-10;
/// One state through the multistate path against its own total.
const ONE_STATE: f64 = 1e-12;
/// The input roots' rotation.
const SEED: u64 = 4715;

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

/// `a b` of two `n × n` row-major matrices, `a` read transposed with
/// `transpose`.
fn product(n: usize, a: &[f64], b: &[f64], transpose: bool) -> Vec<f64> {
    let at = |i: usize, k: usize| {
        if transpose {
            a[k * n + i]
        } else {
            a[i * n + k]
        }
    };
    (0..n * n)
        .map(|ij| (0..n).map(|k| at(ij / n, k) * b[k * n + ij % n]).sum())
        .collect()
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

/// The largest class basis over `n` active orbitals, at least 1.
fn largest_basis(n: usize) -> usize {
    n.pow(3).max(2 * n * n).max(1)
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

/// XMS's H_eff of case `name` (record `c`) over the input roots `roots`
/// (npy order, root r at `r rows`), F_IJ `model` and R `reference`
/// there, at each of `at`: U by `rotation`, the rotated states solved,
/// every pair's couplings, and H_eff, each with its C.
fn xms(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (name, c): (&'static str, &serde_json::Value),
    (roots, model, reference): (&[f64], &[f64], &[f64]),
    at: &[(&'static str, Shift, f64)],
) -> (Vec<f64>, Vec<(EffectiveHamiltonian, Vec<f64>)>) {
    let n = c["nroots"].as_u64().expect("nroots") as usize;
    let rows = roots.len() / n;
    let (_, u) = rotation(model, n).unwrap();
    let turned: Vec<Case> = (0..n)
        .map(|i| {
            let ci = (0..rows)
                .map(|k| (0..n).map(|j| roots[j * rows + k] * u[j * n + i]).sum())
                .collect();
            Case::rotated(name, c, ci)
        })
        .collect();
    let space = turned[0].space;
    let a = space.counts.act;
    let (alpha, beta) = (
        StringSet::new(a, turned[0].electrons.0).unwrap(),
        StringSet::new(a, turned[0].electrons.1).unwrap(),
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
    let on = gpu.stream();
    let sets = (
        strings(budget, on, lease.device(0, spans.0), &alpha),
        strings(budget, on, lease.device(0, spans.1), &beta),
    );
    let cards: Vec<OnCard> = turned.iter().map(|t| OnCard::new(budget, gpu, t)).collect();
    let inputs: Vec<Inputs<'_>> = cards
        .iter()
        .zip(&turned)
        .map(|(card, t)| card.inputs(t))
        .collect();
    let vectors: Vec<DeviceBuf<f64>> = turned.iter().map(|t| device(budget, on, &t.ci)).collect();
    let dim = turned[0].ci.len();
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
                for j in (0..n).filter(|&j| j != i) {
                    let ij = couplings(
                        gpu,
                        &inputs[0],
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
            (effective_hamiltonian(reference, &u, &coupling), coupling)
        })
        .collect();
    (u, out)
}

/// A case's input roots in the npy's order, root r at `r rows`, from
/// `ci`'s (r, I_α, I_β) in Fortran order.
fn roots(name: &str, c: &serde_json::Value) -> Vec<f64> {
    let n = c["nroots"].as_u64().expect("nroots") as usize;
    let inputs = format!("caspt2/{}", c["inputs_of"].as_str().unwrap_or(name));
    let ci = npy(&inputs, "ci");
    let rows = ci.len() / n;
    (0..n * rows)
        .map(|k| ci[k / rows + n * (k % rows)])
        .collect()
}

/// Slow ("Slow cases"): the gate runs H_eff at the LiH cases.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_heff_matches_the_oracle() {
    if fast_tests() {
        return;
    }
    heff_matches_the_oracle(&CASES[..3]);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn lih_heff_matches_the_oracle() {
    heff_matches_the_oracle(&CASES[3..]);
}

/// The module's "H_eff" check over `cases`.
fn heff_matches_the_oracle(cases: &[&'static str]) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let manifest = manifest();
    for &name in cases {
        let c = &manifest["cases"][name];
        let n = c["nroots"].as_u64().expect("nroots") as usize;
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
        let model = numbers(&c["model_fock"]);
        let at = runs(c);
        let (u, got) = xms(
            &budget,
            &gpu,
            (name, c),
            (&roots(name, c), &model, &reference),
            &at,
        );
        let miss = largest(&u, &numbers(&c["rotation"]));
        assert!(miss <= REFERENCE, "{name}: U off the oracle's by {miss:e}");
        let form = &c["forms"]["xms"];
        for ((key, ..), (heff, coupling)) in at.iter().zip(&got) {
            let want = &form["shifts"][key];
            let miss = largest(&heff.reference, &numbers(&form["h_ref"]));
            assert!(miss <= REFERENCE, "{name} {key}: ⟨Ĩ|H|J̃⟩ off by {miss:e}");
            // The oracle's C_II is E_shift; its H_eff's diagonal, and C's
            // here, the corrected E2.
            let states = want["states"].as_array().expect("the states");
            let mut c_ij = numbers(&want["coupling"]);
            let n = states.len();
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
                println!("{name} {key}: {what} off the oracle's by {miss:.2e}");
                assert!(
                    miss <= HEFF,
                    "{name} {key}: {what} off the oracle's by {miss:e}"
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
                    "{name} {key}: H_eff's {what} off the oracle's by {miss:e}, over {bar:e}"
                );
            }
        }
    }
}

/// `len` numbers in ±½ from `seed` (splitmix64).
fn seeded(seed: u64, len: usize) -> Vec<f64> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        })
        .collect()
}

/// A rotation of `n` roots, `n × n` row-major: a Givens turn over every
/// pair by a seeded angle in ±π/2.
fn turn(n: usize) -> Vec<f64> {
    let angles = seeded(SEED, n * n);
    let mut q: Vec<f64> = (0..n * n)
        .map(|ij| f64::from(u8::from(ij / n == ij % n)))
        .collect();
    for p in 0..n {
        for r in p + 1..n {
            let (sin, cos) = (angles[p * n + r] * std::f64::consts::PI).sin_cos();
            for k in 0..n {
                let (x, y) = (q[k * n + p], q[k * n + r]);
                q[k * n + p] = cos * x - sin * y;
                q[k * n + r] = sin * x + cos * y;
            }
        }
    }
    q
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn heff_is_invariant_to_a_rotation_of_the_roots() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let manifest = manifest();
    for name in CASES {
        let c = &manifest["cases"][name];
        let n = c["nroots"].as_u64().expect("nroots") as usize;
        let energies = numbers(&c["casscf_energies"]);
        let diagonal: Vec<f64> = (0..n * n)
            .map(|ij| {
                if ij / n == ij % n {
                    energies[ij / n]
                } else {
                    0.0
                }
            })
            .collect();
        let model = numbers(&c["model_fock"]);
        let at = [runs(c)[0]];
        let input = roots(name, c);
        let (_, plain) = xms(&budget, &gpu, (name, c), (&input, &model, &diagonal), &at);

        // c Q, Qᵀ F Q and Qᵀ diag(E) Q.
        let q = turn(n);
        let rows = input.len() / n;
        let turned: Vec<f64> = (0..n * rows)
            .map(|k| {
                let (r, x) = (k / rows, k % rows);
                (0..n).map(|j| input[j * rows + x] * q[j * n + r]).sum()
            })
            .collect();
        let qt = |m: &[f64]| product(n, &q, &product(n, m, &q, false), true);
        let (_, moved) = xms(
            &budget,
            &gpu,
            (name, c),
            (&turned, &qt(&model), &qt(&diagonal)),
            &at,
        );
        let miss = largest(&plain[0].0.energies, &moved[0].0.energies);
        println!("{name}: H_eff's eigenvalues moved by {miss:.2e} under the rotation");
        assert!(
            miss <= HEFF,
            "{name}: H_eff's eigenvalues moved by {miss:e} under a rotation of the roots"
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn one_state_is_the_state_specific_total() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let case = Case::read("h2o_631g_cas44_casscf");
    let card = OnCard::new(&budget, &gpu, &case);
    let inputs = card.inputs(&case);
    let e_ref = case.record["e_ref"].as_f64().expect("e_ref");
    for (key, shift, ipea) in runs(&case.record) {
        let got = solved(&budget, &gpu, &inputs, (shift, ipea));
        let model = model_fock(&case.canonical, case.dm1(), 1);
        let (_, u) = rotation(&model, 1).unwrap();
        let one = effective_hamiltonian(&[e_ref], &u, &[got.e2]);
        let miss = (one.energies[0] - (e_ref + got.e2)).abs();
        assert!(
            miss <= ONE_STATE && one.original == [1.0],
            "{key}: one state's H_eff off its total by {miss:e}, its vector {:?}",
            one.original
        );
    }
}
