//! `fb_mcscf::caspt2::ipea` on GPU 0 (tier 4; `docs/caspt2.md`, "IPEA",
//! "The bars"): the IPEA shift at the manifest's ε (0.25) at every case of
//! `tests/data/caspt2/`, its inputs `caspt2_fixture.rs`'s.
//!
//! - **The blocks** (`ipea_blocks_match_the_oracle`): `class_block`'s A
//!   with `ipea::add`'s term against the oracle's H0 at its tuple of
//!   distinct external indices plus IPEA's term there, built from the
//!   oracle's metric and the state's γ_tt over the oracle's labels, within
//!   1e-10, the same sums in another order: the oracle's raw term at the
//!   tuple, ½ ε s_P S_PQ at Q = P, and for Srs and Sij also at Q its
//!   active labels swapped, the partner tuple's function.
//! - **The energies** (`ipea_energies_match_the_oracle`): each class's
//!   `shifted_class_energy` at the IPEA but Srs's and Sij's, whose
//!   per-tuple walk keeps PC's cut, and each paired class's ± energy by
//!   `paired`, against the oracle's IPEA uncoupled energy, within 1e-9
//!   hartree: the kept range at OpenMolcas's cut in both, as the
//!   unshifted bar; the term moves λ, never the cut.
//! - **ε = 0** (`a_zero_ipea_is_the_unshifted_run`): `ipea::add` at 0
//!   leaves A bitwise, and `shifted_class_energy` at 0 is
//!   `class_energy`'s energy and amplitudes bitwise, in the same run.
//!
//! One run each, the bars by that analysis (`docs/testing.md`,
//! "Acceptance criteria: one run, a bar from analysis").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::Budget;
use fb_core_gpu::device::{GpuResources, syevd_lwork};
use fb_mcscf::caspt2::classes::{
    block_scratch, class_block, class_energy, class_scratch, paired, shifted_class_energy,
};
use fb_mcscf::caspt2::{Inputs, Shift, ipea};
use fb_mcscf::nevpt2::pc::ClassEnergy;
use fb_mcscf::nevpt2::sc::{Batch, Class};

use crate::caspt2_fixture::{CASES, Case, OnCard, ledger, read, relabel};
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
/// H0 against the oracle's.
const BLOCK: f64 = 1e-10;
/// An uncoupled energy against the oracle's, hartree.
const ENERGY: f64 = 1e-9;

/// The manifest's IPEA ε of `case`.
fn eps(case: &Case) -> f64 {
    case.record["shifts"]["ipea"]
        .as_f64()
        .expect("the IPEA shift")
}

/// The basis of `class` over `n` active orbitals.
fn basis(class: Class, n: usize) -> usize {
    match class {
        Class::Sijr | Class::Srsi => n,
        Class::Srs | Class::Sij => n * n,
        Class::Sr | Class::Si => n.pow(3),
        Class::Sir => 2 * n * n,
        Class::Sijrs => 0,
    }
}

/// s_P of the oracle's label `k` of `class` (README's "The classes and
/// their labels"): γ_tt for each active label its operators create into,
/// 2 − γ_tt for each they annihilate from.
fn s_of(class: Class, n: usize, gamma: &[f64], k: usize) -> f64 {
    let g = |t: usize| gamma[t * n + t];
    let h = |t: usize| 2.0 - g(t);
    let (t, u, v) = (k / (n * n) % n, k / n % n, k % n);
    match class {
        // E_ti E_rj; E_ri E_st.
        Class::Sijr => g(v),
        Class::Srsi => h(v),
        // E_rt E_su; E_ti E_uj.
        Class::Srs => h(u) + h(v),
        Class::Sij => g(u) + g(v),
        // E_ri E_tu and E_ti E_ru, (k, t, u).
        Class::Sir => g(u) + h(v),
        // E_rt E_uv; E_ti E_uv.
        Class::Sr => h(t) + g(u) + h(v),
        Class::Si => g(t) + g(u) + h(v),
        Class::Sijrs => 0.0,
    }
}

/// The class's uncoupled energy at `ipea`, and with `None` its
/// `class_energy`, over the scratch of its widest batch.
fn energy(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    ipea: Option<f64>,
) -> ClassEnergy {
    let c = inputs.space.counts;
    let d = basis(class, c.act);
    let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap();
    let (device, pinned) = class_scratch(class, &c, Batch::Width(0), lwork).unwrap();
    let mut work = budget.device::<f64>(0, device.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let (h, hi, w, i) = (&mut host, &mut host_info, &mut work, &mut info);
    let none = Shift::None;
    let got = match ipea {
        Some(eps) => {
            shifted_class_energy(gpu, class, inputs, Batch::Budget, none, eps, h, hi, w, i)
                .map(|(e, _)| e)
        }
        None => class_energy(gpu, class, inputs, Batch::Budget, h, hi, w, i),
    };
    got.unwrap_or_else(|e| panic!("{class:?}: {e}"))
}

/// `paired`'s ± energy of `class` at `eps`.
fn pm_energy(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    eps: f64,
) -> f64 {
    let c = inputs.space.counts;
    let d = basis(class, c.act);
    let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap();
    let (device, pinned) = class_scratch(class, &c, Batch::Width(0), lwork).unwrap();
    let mut work = budget.device::<f64>(0, device.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let (_, pm) = paired(
        gpu,
        class,
        inputs,
        Batch::Budget,
        eps,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
    .unwrap_or_else(|e| panic!("{class:?}: {e}"));
    pm.energy
}

/// `class_block`'s S and A, row-major `d × d`, and A with `ipea::add`'s
/// term at `eps`.
fn blocks(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
    eps: f64,
) -> [Vec<f64>; 3] {
    let c = inputs.space.counts;
    let d = basis(class, c.act);
    let mut s = budget.device::<f64>(0, d * d);
    let mut a = budget.device::<f64>(0, d * d);
    let mut work = budget.device::<f64>(0, block_scratch(class, &c).unwrap());
    let mut host = Some(budget.pinned::<f64>(0, d * d));
    class_block(gpu, class, inputs, &mut host, &mut s, &mut a, &mut work).unwrap();
    let on = gpu.stream();
    let plain = read(budget, on, &a);
    ipea::add(gpu, class, inputs, eps, &mut host, &s, &mut a).unwrap();
    [read(budget, on, &s), plain, read(budget, on, &a)]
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
fn ipea_blocks_match_the_oracle() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let case = Case::read(name);
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        let (eps, n, gamma) = (eps(&case), case.space.counts.act, case.dm1());
        let dir = format!("caspt2/{name}");
        for (class, factor) in CLASSES {
            let file = format!(
                "{}/tests/data/{dir}/metric_{class:?}.npy",
                env!("CARGO_MANIFEST_DIR")
            );
            if class == Class::Sijrs || !std::path::Path::new(&file).exists() {
                continue;
            }
            let (metric, h0) = (
                npy(&dir, &format!("metric_{class:?}")),
                npy(&dir, &format!("h0_{class:?}")),
            );
            let d = metric.len().isqrt();
            let swaps = matches!(class, Class::Srs | Class::Sij);
            // The oracle's H0 plus IPEA's term at its tuple, Fortran order
            // over its labels: element k is (k % d, k / d).
            let want: Vec<f64> = (0..d * d)
                .map(|k| {
                    let (row, col) = (k % d, k / d);
                    let w = 0.5 * eps * s_of(class, n, gamma, row);
                    let swapped = (row % n) * n + row / n;
                    let term = if row == col || (swaps && col == swapped) {
                        w
                    } else {
                        0.0
                    };
                    h0[k] + term * metric[k]
                })
                .collect();
            let [s, _, a] = blocks(&budget, &gpu, class, &inputs, eps);
            let shift = delta(class, &case) + case.e0;
            let pc = |k: usize| relabel(class, n, k);
            let at = |k: usize| pc(k % d) * d + pc(k / d);
            let got: Vec<f64> = (0..d * d)
                .map(|k| factor * (a[at(k)] + shift * s[at(k)]))
                .collect();
            let miss = max_abs_diff(&got, &want);
            assert!(
                miss <= BLOCK,
                "{name}: {class:?}'s H0 at IPEA {eps} off the oracle's by {miss:e}"
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn ipea_energies_match_the_oracle() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let case = Case::read(name);
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        let eps = eps(&case);
        for (class, _) in CLASSES {
            let want = case.record["energies"]["ipea"]["uncoupled"][format!("{class:?}")]
                .as_f64()
                .expect("an uncoupled energy");
            // Srs's and Sij's per-tuple walk keeps PC's cut at IPEA, so
            // their energy there is the ± blocks' alone.
            let mut got = Vec::new();
            if !matches!(class, Class::Srs | Class::Sij) {
                got.push((
                    "per-tuple",
                    energy(&budget, &gpu, class, &inputs, Some(eps)).energy,
                ));
            }
            if matches!(
                class,
                Class::Sijrs | Class::Sijr | Class::Srsi | Class::Srs | Class::Sij
            ) {
                got.push(("±", pm_energy(&budget, &gpu, class, &inputs, eps)));
            }
            for (what, got) in got {
                let miss = (got - want).abs();
                assert!(
                    miss <= ENERGY,
                    "{name}: {class:?}'s {what} energy at IPEA {eps}, {got}, off the oracle's \
                     {want} by {miss:e}"
                );
            }
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_zero_ipea_is_the_unshifted_run() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for name in CASES {
        let case = Case::read(name);
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        for (class, _) in CLASSES {
            if class != Class::Sijrs && case.space.counts.act > 0 {
                let [_, plain, zero] = blocks(&budget, &gpu, class, &inputs, 0.0);
                assert_eq!(
                    bits(&plain),
                    bits(&zero),
                    "{name}: {class:?}'s A at IPEA 0 is not class_block's bitwise"
                );
            }
            let plain = energy(&budget, &gpu, class, &inputs, None);
            let zero = energy(&budget, &gpu, class, &inputs, Some(0.0));
            assert_eq!(
                (plain.energy.to_bits(), bits(&plain.g)),
                (zero.energy.to_bits(), bits(&zero.g)),
                "{name}: {class:?} at IPEA 0 is not class_energy's bitwise"
            );
        }
    }
}
