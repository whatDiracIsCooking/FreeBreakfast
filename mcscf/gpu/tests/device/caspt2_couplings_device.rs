//! XMS's couplings class by class on GPU 0 (tier 4; `docs/caspt2.md`,
//! "The multistate forms", "The bars"), at `caspt2_random_roots.json`'s
//! two seeded random singlets of the skewed water's CAS(4,4) over its
//! committed `(h, B)`: roots that are not eigenstates of the CAS
//! Hamiltonian, so ⟨Ĩ|H|J̃⟩ has no model-space shortcut, which every
//! SA-CASSCF case's roots have. Each rotated state's inputs are
//! `caspt2_fixture.rs`'s over the oracle's XMS Fock, U `caspt2::rotation`'s
//! of the oracle's F_IJ.
//!
//! **The bar, by analysis, one run**: each class's C_IJ =
//! ⟨Ĩ|H|Ψ1_J̃⟩ (`caspt2::couplings`, each ordered pair over the one XMS
//! frame, unshifted) within 1e-10 of the pair's largest class coupling,
//! the σ bar: C_IJ is a contraction of the pair's transition RDMs with
//! J̃'s amplitudes, whose error at a residual of 1e-13 is under 1e-12 of
//! them over the least denominator of 0.5. Srs and Sij, the two paired
//! classes whose per-tuple walk holds a tuple at its partner's place, are
//! the ones a non-eigenstate pair tells apart.
//!
//! One run (`docs/testing.md`, "Acceptance criteria: one run, a bar from
//! analysis").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_ci::rdm::Parity;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::primitives::max_abs;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::{DeviceBuf, Kind, Layout as Scratch};
use fb_core_gpu::device::{GpuResources, part, syevd_lwork};
use fb_mcscf::caspt2::{CLASSES, Inputs, Shift, Solution, couplings, couplings_scratch, rotation};

use crate::caspt2_fixture::{
    Case, OnCard, device, largest_basis, ledger, manifest_of, numbers, solved, strings,
};
use crate::nevpt2_reference::npy;

/// The random roots' manifest.
const DOCUMENT: &str = "caspt2_random_roots.json";
/// Its case.
const CASE: &str = "h2o_skew_631g_cas44_random2";
/// Each class's coupling against the oracle's, over the pair's largest.
const RELATIVE: f64 = 1e-10;
/// U against the oracle's.
const ROTATION: f64 = 1e-10;
/// The residual each rotated state's solve stops at.
const RESIDUAL: f64 = 1e-13;

#[test]
#[ignore = "tier 4: needs a GPU"]
fn random_roots_couplings_match_the_oracle_class_by_class() {
    let buffers = ledger();
    let budget = buffers.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let manifest = manifest_of(DOCUMENT);
    let c = &manifest["cases"][CASE];
    let n = c["nroots"].as_u64().expect("nroots") as usize;
    // ci's npy is (r, I_α, I_β) in Fortran order.
    let ci = npy(&format!("caspt2/{CASE}"), "ci");
    let rows = ci.len() / n;
    let roots: Vec<f64> = (0..n * rows)
        .map(|k| ci[k / rows + n * (k % rows)])
        .collect();
    let (_, u) = rotation(&numbers(&c["model_fock"]), n).unwrap();
    let miss = max_abs_diff(&u, &numbers(&c["rotation"]));
    assert!(miss <= ROTATION, "U off the oracle's by {miss:e}");
    let turned: Vec<Case> = (0..n)
        .map(|i| {
            let ci = (0..rows)
                .map(|k| (0..n).map(|j| roots[j * rows + k] * u[j * n + i]).sum())
                .collect();
            Case::rotated(CASE, c, ci)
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
        strings(&budget, on, lease.device(0, spans.0), &alpha),
        strings(&budget, on, lease.device(0, spans.1), &beta),
    );
    let cards: Vec<OnCard> = turned
        .iter()
        .map(|t| OnCard::new(&budget, &gpu, t))
        .collect();
    let inputs: Vec<Inputs<'_>> = cards
        .iter()
        .zip(&turned)
        .map(|(card, t)| card.inputs(t))
        .collect();
    let vectors: Vec<DeviceBuf<f64>> = turned.iter().map(|t| device(&budget, on, &t.ci)).collect();
    let dim = turned[0].ci.len();
    let lwork = syevd_lwork(1..=largest_basis(a), |k| gpu.syevd_lwork(k)).unwrap();
    let (len, pinned) = couplings_scratch(&space, dim, Parity::None, lwork).unwrap();
    let mut work = budget.device::<f64>(0, len.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let solutions: Vec<Solution> = inputs
        .iter()
        .map(|x| solved(&budget, &gpu, x, (Shift::None, 0.0), RESIDUAL))
        .collect();
    let want = &c["coupling_classes"];
    for i in 0..n {
        for j in (0..n).filter(|&j| j != i) {
            let got = couplings(
                &gpu,
                &inputs[0],
                ((&sets.0, &sets.1), Parity::None),
                (&part(&vectors[i], 0, dim), &part(&vectors[j], 0, dim)),
                &solutions[j],
                &mut host,
                &mut host_info,
                &mut work,
                &mut info,
            )
            .unwrap_or_else(|e| panic!("({i}, {j}): {e}"));
            let oracle: Vec<f64> = (CLASSES.iter())
                .map(|k| want[format!("{k:?}")][i][j].as_f64().expect("a coupling"))
                .collect();
            let scale = max_abs(&oracle);
            for ((class, got), want) in CLASSES.iter().zip(got).zip(&oracle) {
                let miss = (got - want).abs() / scale;
                println!("({i}, {j}) {class:?}: {got:.15e} against {want:.15e}, {miss:.1e}");
                assert!(
                    miss <= RELATIVE,
                    "({i}, {j}) {class:?}: {got:e} off the oracle's {want:e} by {miss:e} of \
                     the pair's largest"
                );
            }
        }
    }
}
