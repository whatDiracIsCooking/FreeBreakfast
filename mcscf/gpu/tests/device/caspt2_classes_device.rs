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
//!   labels PC's but Sr's, Si's and Sir's (`relabel`). Sijrs has no block: the oracle's H0 is its metric times
//!   Δ + E0, A = 0.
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
//! One run each, the bars by that analysis (`docs/testing.md`,
//! "Acceptance criteria: one run, a bar from analysis"). The manifest
//! writes an empty class's least denominator as `Infinity`, which is no
//! JSON; none is read here, so each is read as `null`.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_ci::rdm::{Parity, rdm4_f, rdm4_f_scratch_len};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Kind, Layout as Scratch, Ledger};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, Stream, part, syevd_lwork};
use fb_mcscf::caspt2::classes::{block_scratch, class_block, class_energy, class_scratch};
use fb_mcscf::caspt2::{Canonical, Inputs, Space};
use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
use fb_mcscf::nevpt2::sc::{Batch, Class};

use crate::nevpt2_reference::npy;

/// Every case of the oracle's.
const CASES: [&str; 7] = [
    "h2o_631g_cas00_rhf",
    "h2o_631g_cas22_casscf",
    "h2o_631g_cas22_random",
    "h2o_631g_cas44_casscf",
    "h2o_631g_cas44_random",
    "h2o_631g_cas44_casci",
    "h2o_631g_cas44_casscf_fc",
];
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

/// The oracle's manifest, `Infinity` read as `null`.
fn manifest() -> serde_json::Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/caspt2/caspt2_cases.json"
    );
    let text = std::fs::read_to_string(path).expect("the manifest");
    serde_json::from_str(&text.replace("Infinity", "null")).expect("the manifest")
}

/// `E_pq v` over the CI vector `v` (`n_α × n_β`, Fortran order).
fn apply(
    n: usize,
    (alpha, beta): (&StringSet, &StringSet),
    (p, q): (usize, usize),
    v: &[f64],
) -> Vec<f64> {
    let (na, nb) = (alpha.count(), beta.count());
    let mut w = vec![0.0; v.len()];
    for ia in 0..na {
        for link in alpha.replacements(ia) {
            if link.target == u32::MAX || (link.p as usize, link.q as usize) != (p, q) {
                continue;
            }
            let (j, sign) = (link.target as usize, f64::from(link.sign));
            for ib in 0..nb {
                w[j + na * ib] += sign * v[ia + na * ib];
            }
        }
    }
    for ib in 0..nb {
        for link in beta.replacements(ib) {
            if link.target == u32::MAX || (link.p as usize, link.q as usize) != (p, q) {
                continue;
            }
            let (j, sign) = (link.target as usize, f64::from(link.sign));
            for ia in 0..na {
                w[ia + na * j] += sign * v[ia + na * ib];
            }
        }
    }
    let _ = n;
    w
}

/// dm1, dm2 and dm3 of `ci`, `⟨E_pq⟩`, `⟨E_pq E_rs⟩` and
/// `⟨E_pq E_rs E_tu⟩` row-major: `⟨c| E_pq = (E_qp |c⟩)ᵀ` against
/// `E_rs E_tu |c⟩`.
fn rdms(n: usize, electrons: (usize, usize), ci: &[f64]) -> [Vec<f64>; 3] {
    if n == 0 {
        return [vec![], vec![], vec![]];
    }
    let sets = (
        &StringSet::new(n, electrons.0).unwrap(),
        &StringSet::new(n, electrons.1).unwrap(),
    );
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    let one: Vec<Vec<f64>> = (0..n * n)
        .map(|k| apply(n, sets, (k / n, k % n), ci))
        .collect();
    let two: Vec<Vec<f64>> = (0..n.pow(4))
        .map(|k| {
            apply(
                n,
                sets,
                (k / n.pow(3), (k / (n * n)) % n),
                &one[k % (n * n)],
            )
        })
        .collect();
    let bra = |pq: usize| &one[(pq % n) * n + pq / n];
    let dm1 = (0..n * n).map(|pq| dot(bra(pq), ci)).collect();
    let dm2 = (0..n.pow(4))
        .map(|k| dot(bra(k / (n * n)), &one[k % (n * n)]))
        .collect();
    let dm3 = (0..n.pow(6))
        .map(|k| dot(bra(k / n.pow(4)), &two[k % n.pow(4)]))
        .collect();
    [dm1, dm2, dm3]
}

/// One case's oracle arrays on the host.
struct Case {
    name: &'static str,
    space: Space,
    canonical: Canonical,
    e0: f64,
    fock: Vec<f64>,
    /// F^I = h + Σ_i [2 (pq|ii) − (pi|iq)] over the whole core, `n_mo²`.
    inactive: Vec<f64>,
    /// The CI vector in `fb_ci`'s full layout, `[α][β]`, and its strings.
    ci: Vec<f64>,
    electrons: (usize, usize),
    /// B_aa, B_ca, B_va, B_cv and B_vc, `[x][y][Q]`, the correlated core's.
    blocks: [Vec<f64>; 5],
    rdms: [Vec<f64>; 3],
    record: serde_json::Value,
}

impl Case {
    fn read(name: &'static str) -> Case {
        let manifest = manifest();
        let c = &manifest["cases"][name];
        let size = |key: &str| c[key].as_u64().expect(key) as usize;
        let (n_core, frozen, act, virt, aux) = (
            size("ncore"),
            size("nfrozen"),
            size("nact"),
            size("nvirt"),
            size("naux"),
        );
        let core = n_core - frozen;
        let space = Space {
            counts: Counts {
                aux,
                core,
                act,
                virt,
            },
            frozen,
        };
        let m = space.n_mo();
        let inputs = format!("caspt2/{}", c["inputs_of"].as_str().unwrap_or(name));
        let electrons: Vec<usize> = (c["nelecas"].as_array().expect("nelecas").iter())
            .map(|x| x.as_u64().expect("a count") as usize)
            .collect();
        let fock = npy(&format!("caspt2/{name}"), "fock");
        let diagonal = |p: usize| fock[p * (m + 1)];
        let canonical = Canonical {
            e_core: (0..n_core).map(diagonal).collect(),
            f_act: (0..act * act)
                .map(|k| fock[(n_core + k / act) * m + n_core + k % act])
                .collect(),
            e_virt: (n_core + act..m).map(diagonal).collect(),
        };
        // B's npy is (Q, p, q) in Fortran order: `[p][q][Q]` for a
        // symmetric B_Q.
        let b = npy(&inputs, "b");
        let (c0, a0, v0) = (frozen, n_core, n_core + act);
        let block = |(x0, nx): (usize, usize), (y0, ny): (usize, usize)| -> Vec<f64> {
            let mut out = Vec::with_capacity(nx * ny * aux);
            for x in x0..x0 + nx {
                for y in y0..y0 + ny {
                    out.extend((0..aux).map(|q| b[q + aux * (x * m + y)]));
                }
            }
            out
        };
        let (cs, as_, vs) = ((c0, core), (a0, act), (v0, virt));
        let h1 = npy(&inputs, "h1");
        let eri = |p: usize, q: usize, r: usize, s: usize| -> f64 {
            (0..aux)
                .map(|x| b[x + aux * (p * m + q)] * b[x + aux * (r * m + s)])
                .sum()
        };
        let inactive = (0..m * m)
            .map(|k| {
                let (p, q) = (k / m, k % m);
                h1[p + m * q]
                    + (0..n_core)
                        .map(|i| 2.0 * eri(p, q, i, i) - eri(p, i, i, q))
                        .sum::<f64>()
            })
            .collect();
        let ci_npy = npy(&inputs, "ci");
        let (na, nb) = (ci_count(act, electrons[0]), ci_count(act, electrons[1]));
        let ci = (0..na * nb)
            .map(|k| ci_npy[k / nb + na * (k % nb)])
            .collect();
        Case {
            name,
            space,
            canonical,
            e0: c["e0"].as_f64().expect("e0"),
            fock,
            blocks: [
                block(as_, as_),
                block(cs, as_),
                block(vs, as_),
                block(cs, vs),
                block(vs, cs),
            ],
            rdms: rdms(act, (electrons[0], electrons[1]), &ci_npy),
            inactive,
            ci,
            electrons: (electrons[0], electrons[1]),
            record: c.clone(),
        }
    }
}

/// The strings of `electrons` over `n` orbitals, one at none.
fn ci_count(n: usize, electrons: usize) -> usize {
    if n == 0 {
        1
    } else {
        StringSet::new(n, electrons).unwrap().count()
    }
}

/// `data` uploaded into a device buffer, at least one double long.
fn device(budget: &Budget<'_>, stream: &Stream, data: &[f64]) -> DeviceBuf<f64> {
    let mut d = budget.device::<f64>(0, data.len().max(1));
    let mut p = budget.pinned::<f64>(0, data.len().max(1));
    p[..data.len()].copy_from_slice(data);
    drop(stream.upload(&mut d, p).unwrap().sync().unwrap());
    d
}

/// `d` read back to the host, after `stream` drains.
fn read(budget: &Budget<'_>, stream: &Stream, d: &impl DeviceSlice<f64>) -> Vec<f64> {
    let host = budget.pinned::<f64>(0, d.len());
    stream.download(host, d).unwrap().sync().unwrap().to_vec()
}

/// A case's arrays on GPU 0.
struct OnCard {
    fock: DeviceBuf<f64>,
    inactive: DeviceBuf<f64>,
    blocks: [DeviceBuf<f64>; 5],
    rdms: [DeviceBuf<f64>; 3],
    /// dm4f, at least one double: `None` at no active orbital.
    dm4f: Option<DeviceBuf<f64>>,
}

impl OnCard {
    fn new(budget: &Budget<'_>, gpu: &GpuResources, case: &Case) -> OnCard {
        let stream = gpu.stream();
        OnCard {
            fock: device(budget, stream, &case.fock),
            inactive: device(budget, stream, &case.inactive),
            blocks: case.blocks.each_ref().map(|b| device(budget, stream, b)),
            rdms: case.rdms.each_ref().map(|r| device(budget, stream, r)),
            dm4f: (case.space.counts.act > 0).then(|| dm4f(budget, gpu, case)),
        }
    }

    /// The state's [`Inputs`], each array its own length.
    fn inputs<'a>(&'a self, case: &'a Case) -> Inputs<'a> {
        let whole = |d: &'a DeviceBuf<f64>, len: usize| -> Part<'a, f64> { part(d, 0, len) };
        let [aa, ca, va, cv, vc] = &self.blocks;
        let [dm1, dm2, dm3] = &self.rdms;
        let lens = case.blocks.each_ref().map(Vec::len);
        Inputs {
            space: case.space,
            blocks: MoBlocks {
                aa: whole(aa, lens[0]),
                ca: whole(ca, lens[1]),
                va: whole(va, lens[2]),
                cv: whole(cv, lens[3]),
                vc: whole(vc, lens[4]),
            },
            fock: whole(&self.fock, case.fock.len()),
            canonical: &case.canonical,
            inactive: whole(&self.inactive, case.inactive.len()),
            e0: case.e0,
            dm1: whole(dm1, case.rdms[0].len()),
            dm2: whole(dm2, case.rdms[1].len()),
            dm3: whole(dm3, case.rdms[2].len()),
            dm4f: self.dm4f.as_ref().map(|d| whole(d, d.len())),
        }
    }
}

/// dm4f of the case's CI vector over its f_tu, `fb_ci::rdm::rdm4_f`'s
/// at one tile: the call a state makes to fill its inputs' slot.
fn dm4f(budget: &Budget<'_>, gpu: &GpuResources, case: &Case) -> DeviceBuf<f64> {
    let stream = gpu.stream();
    let n = case.space.counts.act;
    let (alpha, beta) = (
        StringSet::new(n, case.electrons.0).unwrap(),
        StringSet::new(n, case.electrons.1).unwrap(),
    );
    let mut at = Scratch::new();
    let spans = (
        at.span(DeviceStringSet::staging_len(&alpha)),
        at.span(DeviceStringSet::staging_len(&beta)),
    );
    let tables = ledger();
    tables.budget("tables").scratch(0, Kind::Device, at.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let strings = |table, set: &StringSet| {
        let mut copy = DeviceStringSet::new(table, set);
        let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(set));
        drop(copy.upload(stream, set, staging).unwrap().sync().unwrap());
        copy
    };
    let sets = (
        strings(lease.device(0, spans.0), &alpha),
        strings(lease.device(0, spans.1), &beta),
    );
    let (c, f) = (
        device(budget, stream, &case.ci),
        device(budget, stream, &case.canonical.f_act),
    );
    let mut out = budget.device::<f64>(0, n.pow(6));
    let len = rdm4_f_scratch_len(n, case.ci.len(), case.ci.len(), Parity::None);
    let mut work = budget.device::<f64>(0, len);
    rdm4_f(
        gpu,
        (&sets.0, &sets.1),
        (&part(&c, 0, case.ci.len()), Parity::None),
        &f,
        &mut out,
        &mut work,
    )
    .unwrap();
    stream.sync().unwrap();
    out
}

/// PC's basis index of the oracle's label index `k` of `class`, its basis
/// over `n` active orbitals: Sr's and Si's oracle (t, u, v) is PC's
/// (u, t, v); Sir's oracle lays its two functions innermost, (t, u, k),
/// and PC outermost, (k, t, u); every other class's is its own.
fn relabel(class: Class, n: usize, k: usize) -> usize {
    match class {
        Class::Sr | Class::Si => {
            let (t, u, v) = (k / (n * n), (k / n) % n, k % n);
            (u * n + t) * n + v
        }
        Class::Sir => {
            let (t, u, x) = (k / (2 * n), (k / 2) % n, k % 2);
            (x * n + t) * n + u
        }
        _ => k,
    }
}

fn ledger() -> Ledger {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Ledger::new(caps, Backing::Real, vec![0], false)
}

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

/// The largest |x − y| over two arrays.
fn largest(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    x.iter()
        .zip(y)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn metric_and_fock_block_match_the_oracle() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let on = gpu.stream();
    for name in CASES {
        let case = Case::read(name);
        let card = OnCard::new(&budget, &gpu, &case);
        let inputs = card.inputs(&case);
        let dir = format!("caspt2/{name}");
        for (class, factor) in CLASSES {
            let file = format!(
                "{}/tests/data/{dir}/metric_{class:?}.npy",
                env!("CARGO_MANIFEST_DIR")
            );
            if !std::path::Path::new(&file).exists() {
                continue;
            }
            let (metric, h0) = (
                npy(&dir, &format!("metric_{class:?}")),
                npy(&dir, &format!("h0_{class:?}")),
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
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let case = Case::read(name);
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
