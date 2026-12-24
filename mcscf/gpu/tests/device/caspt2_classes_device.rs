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
//! - **The ± coordinates** (`pm_bases_are_orthonormal_in_their_metrics`,
//!   `pm_energies_are_pcs`, `t_is_the_projection_onto_the_kept_range`):
//!   each paired class's `paired`, U_±ᵀ S_± U_± = 1 within 1e-12 over
//!   S_± = S_d ± S_x from `class_block`'s S (a Gram of unit-scale
//!   columns); its uncoupled energy against `class_energy`'s within
//!   1e-12 hartree, the same terms reassociated, and its `ClassEnergy`
//!   bitwise `class_energy`'s; and over the per-tuple metric G of PC's
//!   functions Ω_t U (the module's "The ± coordinates"), Tᵀ G T z = z and
//!   G T Tᵀ G y = G y for seeded z and y, within 1e-12 of the largest:
//!   T z is the same function, and Tᵀ G the projection onto the kept
//!   range, which the σ wrap `Tᵀ σ T` rests on. Sijrs's ± basis is
//!   orthonormal by construction; the last check is its.
//!
//! The gate runs T's identities at CAS(2,2) and at the frozen O 1s
//! (`t_is_the_projection_onto_the_kept_range_at_two_cases`); every case is
//! slow, the nightly's (`docs/testing.md`, "Slow cases").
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

use fb_core::testing::fast_tests;
use fb_core_gpu::budget::Budget;
use fb_core_gpu::device::{GpuResources, syevd_lwork};
use fb_mcscf::caspt2::Inputs;
use fb_mcscf::caspt2::classes::{
    Paired, block_scratch, class_block, class_energy, class_scratch, paired,
};
use fb_mcscf::nevpt2::pc::ClassEnergy;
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

/// The paired classes.
const PAIRED: [Class; 5] = [
    Class::Sijrs,
    Class::Sijr,
    Class::Srsi,
    Class::Srs,
    Class::Sij,
];
/// The ± coordinates' identities, relative to their largest.
const PM: f64 = 1e-12;
/// The gate's cases of T's identities: CAS(2,2) and the frozen O 1s at
/// CAS(4,4), every paired class at both active sizes and the frozen
/// offset; the rest are the slow case's.
const GATE_CASES: [&str; 2] = ["h2o_631g_cas22_casscf", "h2o_631g_cas44_casscf_fc"];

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
    blocks_match(CASES.map(Case::read));
}

/// S and A of every class at each of `cases` against its oracle's metric
/// and H0 (the module's "The blocks").
pub(crate) fn blocks_match(cases: impl IntoIterator<Item = Case>) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let on = gpu.stream();
    for case in cases {
        let name = case.name;
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        let dir = &case.dir;
        for (class, factor) in CLASSES {
            let file = format!(
                "{}/tests/data/{dir}/metric_{class:?}.npy",
                env!("CARGO_MANIFEST_DIR")
            );
            if !std::path::Path::new(&file).exists() {
                continue;
            }
            let (metric, h0) = (
                npy(dir, &format!("metric_{class:?}")),
                npy(dir, &format!("h0_{class:?}")),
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
    uncoupled_energies_match(CASES.map(Case::read));
}

/// Each class's uncoupled energy at each of `cases`, and their sum,
/// against its oracle's (the module's "The uncoupled energies").
pub(crate) fn uncoupled_energies_match(cases: impl IntoIterator<Item = Case>) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for case in cases {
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

/// `class`'s basis size.
fn basis(class: Class, n: usize) -> usize {
    match class {
        Class::Sijr | Class::Srsi => n,
        Class::Srs | Class::Sij => n * n,
        Class::Sr | Class::Si => n.pow(3),
        Class::Sir => 2 * n * n,
        Class::Sijrs => 0,
    }
}

/// `paired`'s answer for `class`, at the widest batch the scratch holds.
fn pm(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    class: Class,
    inputs: &Inputs<'_>,
) -> (ClassEnergy, Paired) {
    let c = inputs.space.counts;
    let d = basis(class, c.act);
    let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap();
    let (device, pinned) = class_scratch(class, &c, Batch::Width(0), lwork).unwrap();
    let mut work = budget.device::<f64>(0, device.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    paired(
        gpu,
        class,
        inputs,
        Batch::Budget,
        0.0,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
    .unwrap_or_else(|e| panic!("{class:?}: {e}"))
}

/// `class_block`'s S of `class`, row-major `d × d`, symmetrized.
fn metric(budget: &Budget<'_>, gpu: &GpuResources, class: Class, inputs: &Inputs<'_>) -> Vec<f64> {
    let c = inputs.space.counts;
    let d = basis(class, c.act);
    let mut s = budget.device::<f64>(0, d * d);
    let mut a = budget.device::<f64>(0, d * d);
    let mut work = budget.device::<f64>(0, block_scratch(class, &c).unwrap());
    let mut host = Some(budget.pinned::<f64>(0, d * d));
    class_block(gpu, class, inputs, &mut host, &mut s, &mut a, &mut work).unwrap();
    let s = read(budget, gpu.stream(), &s);
    (0..d * d)
        .map(|k| 0.5 * (s[k] + s[(k % d) * d + k / d]))
        .collect()
}

/// S P: S with its column pair (a, b) read as (b, a), over `n` labels.
fn swapped(s: &[f64], n: usize) -> Vec<f64> {
    let d = n * n;
    (0..d * d)
        .map(|k| {
            let (row, col) = (k / d, k % d);
            s[row * d + (col % n) * n + col / n]
        })
        .collect()
}

/// `aᵀ s b` over column-major `a` (`d × ka`) and `b` (`d × kb`), `s`
/// row-major `d × d`: `ka × kb` column-major.
fn sandwich(a: &[f64], s: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let (ka, kb) = (a.len() / d, b.len() / d);
    let mut out = vec![0.0; ka * kb];
    for l in 0..kb {
        let sb: Vec<f64> = (0..d)
            .map(|p| (0..d).map(|q| s[p * d + q] * b[l * d + q]).sum())
            .collect();
        for k in 0..ka {
            out[l * ka + k] = (0..d).map(|p| a[k * d + p] * sb[p]).sum();
        }
    }
    out
}

/// S_d and S_x of a paired class over PC's S (the page's "The classes"):
/// Sijr's and Srsi's 2 S and −S, Srs's and Sij's S and S P.
fn direct_exchange(class: Class, s: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    match class {
        Class::Sijr | Class::Srsi => (
            s.iter().map(|x| 2.0 * x).collect(),
            s.iter().map(|x| -x).collect(),
        ),
        _ => (s.to_vec(), swapped(s, n)),
    }
}

/// The per-tuple metric G of PC's functions Ω_t U applied to `y` (`m` a
/// tuple): `D y_t + X y_t′`, D = Uᵀ S_d U and X = Uᵀ S_x U, t′ the tuple's
/// exchange partner, `(D + X) y_t` where the two are one; Sijrs's raw
/// E_ri E_sj, 4 a function and −2 its exchange, E_ri E_sj = E_sj E_ri its
/// duplicate.
fn gram(
    class: Class,
    (nc, nv): (usize, usize),
    (dd, xx, m): (&[f64], &[f64], usize),
    y: &[f64],
) -> Vec<f64> {
    let mut out = vec![0.0; y.len()];
    if class == Class::Sijrs {
        let at = |i: usize, r: usize, j: usize, s: usize| ((i * nv + r) * nc + j) * nv + s;
        for i in 0..nc {
            for r in 0..nv {
                for j in 0..nc {
                    for s in 0..nv {
                        out[at(i, r, j, s)] = 4.0 * (y[at(i, r, j, s)] + y[at(j, s, i, r)])
                            - 2.0 * (y[at(i, s, j, r)] + y[at(j, r, i, s)]);
                    }
                }
            }
        }
        return out;
    }
    let tuples = y.len() / m;
    let partner = |t: usize| match class {
        Class::Sijr => (t / (nc * nc)) * nc * nc + (t % nc) * nc + (t / nc) % nc,
        Class::Srsi => {
            let (r, s, i) = (t / (nv * nc), (t / nc) % nv, t % nc);
            (s * nv + r) * nc + i
        }
        Class::Srs => (t % nv) * nv + t / nv,
        _ => (t % nc) * nc + t / nc,
    };
    let apply = |a: &[f64], v: &[f64], out: &mut [f64]| {
        for (row, o) in out.iter_mut().enumerate() {
            *o += (0..m).map(|k| a[row + m * k] * v[k]).sum::<f64>();
        }
    };
    for t in 0..tuples {
        let p = partner(t);
        let (own, other) = (&y[t * m..(t + 1) * m], &y[p * m..(p + 1) * m]);
        let to = &mut out[t * m..(t + 1) * m];
        apply(dd, own, to);
        apply(xx, other, to);
    }
    out
}

/// Each paired class with perturbers at each of `cases`.
fn each_paired(
    cases: &[&'static str],
    mut check: impl FnMut(&Case, Class, &Inputs<'_>, &Budget<'_>, &GpuResources),
) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in cases {
        let case = Case::read(name);
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        for class in PAIRED {
            check(&case, class, &inputs, &budget, &gpu);
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn pm_bases_are_orthonormal_in_their_metrics() {
    each_paired(&CASES, |case, class, inputs, budget, gpu| {
        let n = case.space.counts.act;
        let d = basis(class, n);
        if class == Class::Sijrs || n == 0 {
            return;
        }
        let (_, pm) = pm(budget, gpu, class, inputs);
        let (sd, sx) = direct_exchange(class, &metric(budget, gpu, class, inputs), n);
        for (b, sign) in [(0, 1.0), (1, -1.0)] {
            let u = &pm.u[b];
            if u.is_empty() {
                continue;
            }
            let s_pm: Vec<f64> = sd.iter().zip(&sx).map(|(d, x)| d + sign * x).collect();
            // Over unit-length columns w_k = U_k / |U_k|, against
            // δ_kl / |U_k|², relative to S_±'s largest element.
            let gram = sandwich(u, &s_pm, u, d);
            let mb = u.len() / d;
            let norms: Vec<f64> = u
                .chunks(d)
                .map(|c| c.iter().map(|x| x * x).sum::<f64>().sqrt())
                .collect();
            let top = s_pm.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
            let miss = (0..mb * mb)
                .map(|k| {
                    let (row, col) = (k % mb, k / mb);
                    let want = f64::from(u8::from(row == col));
                    (gram[k] - want).abs() / (norms[row] * norms[col] * top)
                })
                .fold(0.0, f64::max);
            assert!(
                miss <= PM,
                "{}: {class:?}'s U_{}ᵀ S U off 1 by {miss:e} over unit columns",
                case.name,
                if b == 0 { "+" } else { "−" }
            );
        }
    });
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn pm_energies_are_pcs() {
    each_paired(&CASES, |case, class, inputs, budget, gpu| {
        let want = energy(budget, gpu, class, inputs, Batch::Budget);
        let (pc, pm) = pm(budget, gpu, class, inputs);
        assert_eq!(
            pc.energy.to_bits(),
            want.to_bits(),
            "{}: {class:?}'s PC energy beside the ± coordinates moved",
            case.name
        );
        let miss = (pm.energy - want).abs();
        assert!(
            miss <= PM,
            "{}: {class:?}'s ± energy {} off PC's {want} by {miss:e}",
            case.name,
            pm.energy
        );
    });
}

/// T's two identities at each paired class of `cases`.
fn t_is_the_projection_onto_the_kept_range_at(cases: &[&'static str]) {
    each_paired(cases, |case, class, inputs, budget, gpu| {
        let c = case.space.counts;
        let n = c.act;
        if class != Class::Sijrs && n == 0 {
            return;
        }
        let (pc, pm) = pm(budget, gpu, class, inputs);
        let m = pm.m;
        let (dd, xx) = if class == Class::Sijrs {
            (Vec::new(), Vec::new())
        } else {
            let d = basis(class, n);
            let (sd, sx) = direct_exchange(class, &metric(budget, gpu, class, inputs), n);
            (
                sandwich(&pc.u, &sd, &pc.u, d),
                sandwich(&pc.u, &sx, &pc.u, d),
            )
        };
        let g = |y: &[f64]| gram(class, (c.core, c.virt), (&dd, &xx, m), y);
        // Each coordinate's unit: the length of its function's raw
        // coefficients, |U_k| (Sijrs's 1), times S_d's largest element.
        let (top, unit_pm, unit_pt): (f64, [Vec<f64>; 2], Vec<f64>) = if class == Class::Sijrs {
            let tuples = c.core * c.virt * c.core * c.virt;
            (
                4.0,
                [0, 1].map(|b| vec![1.0; pm.pairs(b)]),
                vec![1.0; tuples],
            )
        } else {
            let d = basis(class, n);
            let len = |u: &[f64]| -> Vec<f64> {
                u.chunks(d)
                    .map(|c| c.iter().map(|x| x * x).sum::<f64>().sqrt())
                    .collect()
            };
            let (sd, _) = direct_exchange(class, &metric(budget, gpu, class, inputs), n);
            let top = sd.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
            let pt = len(&pc.u);
            (
                top,
                [0, 1].map(|b| {
                    let k = len(&pm.u[b]);
                    (0..pm.pairs(b)).flat_map(|_| k.iter().copied()).collect()
                }),
                (0..pc.g.len() / m)
                    .flat_map(|_| pt.iter().copied())
                    .collect(),
            )
        };
        // Tᵀ G T = 1: the ± basis is orthonormal in the per-tuple metric.
        let lens = [unit_pm[0].len(), unit_pm[1].len()];
        let mut miss = 0.0_f64;
        for b in 0..2 {
            for col in 0..lens[b] {
                let mut z = [vec![0.0; lens[0]], vec![0.0; lens[1]]];
                z[b][col] = 1.0;
                let got = pm.to_pm(&g(&pm.to_tuples([&z[0], &z[1]])));
                for r in 0..2 {
                    for (row, v) in got[r].iter().enumerate() {
                        let want = f64::from(u8::from(r == b && row == col));
                        let unit = unit_pm[r][row] * unit_pm[b][col] * top;
                        miss = miss.max((v - want).abs() / unit);
                    }
                }
            }
        }
        assert!(
            miss <= PM,
            "{}: {class:?}'s Tᵀ G T off 1 by {miss:e} over unit coordinates",
            case.name
        );
        // G T Tᵀ G = G: a per-tuple vector there and back is its
        // projection onto the kept range, the same function.
        let mut miss = 0.0_f64;
        for col in 0..unit_pt.len() {
            let mut y = vec![0.0; unit_pt.len()];
            y[col] = 1.0;
            let gy = g(&y);
            let pm_y = pm.to_pm(&gy);
            let again = g(&pm.to_tuples([&pm_y[0], &pm_y[1]]));
            for (row, (a, w)) in again.iter().zip(&gy).enumerate() {
                miss = miss.max((a - w).abs() / (unit_pt[row] * unit_pt[col] * top));
            }
        }
        assert!(
            miss <= PM,
            "{}: {class:?}'s G T Tᵀ G off G by {miss:e} over unit coordinates",
            case.name
        );
    });
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn t_is_the_projection_onto_the_kept_range_at_two_cases() {
    t_is_the_projection_onto_the_kept_range_at(&GATE_CASES);
}

/// Slow ("Slow cases"): the gate runs [`GATE_CASES`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn t_is_the_projection_onto_the_kept_range() {
    if fast_tests() {
        return;
    }
    t_is_the_projection_onto_the_kept_range_at(&CASES);
}
