//! `fb_mcscf::nevpt2::pc`'s Sijr, Srsi, Srs and Sij on GPU 0 (tier 4),
//! from golden B blocks, RDMs, active integrals and orbital energies
//! (`mcscf/gpu/tests/data/README.md`, "`nevpt2/`" and "`qd_nevpt2/`"):
//!
//! - **Each class against block2's** `pc_class_energies` on the five
//!   `nevpt2/` cases, within 1e-7 hartree: the goldens' own agreement with
//!   the fitted reference (`docs/nevpt2.md`, "The bars"), far above one
//!   run's rounding through two eigensolves of order at most `n_act²`. Srs
//!   and Sij read dm3: the golden one up to CAS(8,8), `fb_ci::rdm::rdm3`'s
//!   of the golden CI vector past it (within 1e-10 of PySCF's on each
//!   element, `fb-ci`'s `tests/rdm3_device.rs`).
//! - **Each class in batches of three against itself whole**: the energy
//!   within 1e-13, the same dropped count, and every amplitude within
//!   1e-10; and from the budget at its least, a batch of one, the energy
//!   within 1e-13 and the same count. The solve is the same, and the slabs' elements differ by a
//!   gemm's blocking alone, so only the sum over the tuples reassociates;
//!   an amplitude `y / (λ + Δ)` carries its denominator's conditioning.
//! - **The generator's dropped counts**: the `nevpt2/` cases record none,
//!   so the cut is held to `qd_nevpt2/`'s `pc_dropped`, each root's own
//!   metrics' cut counts, on its seven cases, every root from its own
//!   `pair_I_I` RDMs, with the energies to block2's `pc_class_energies`
//!   at the same 1e-7 hartree.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::path::{Path, PathBuf};

use fb_ci::rdm::{rdm3, rdm3_scratch_len};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Kind, Layout, Ledger};
use fb_core_gpu::device::{GpuResources, Part, Stream, part, syevd_lwork};
use fb_io::npy::read_npy;
use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
use fb_mcscf::nevpt2::pc::{ClassEnergy, class_energy, scratch};
use fb_mcscf::nevpt2::sc::{Batch, Class, EnergyInputs};

/// Every case of `nevpt2/`, the largest last.
const CASES: [&str; 5] = [
    "n2_ccpvdz_cas44_df",
    "n2_ccpvdz_cas44_casscf_df",
    "n2_ccpvdz_cas88_df",
    "n2_ccpvdz_cas1010_df",
    "n2_ccpvtz_cas1010_df",
];

/// Every case of `qd_nevpt2/`.
const QD_CASES: [&str; 7] = [
    "h2co_ccpvdz_sa2",
    "h2co_ccpvdz_sa2_weighted",
    "h2co_skew_ccpvdz_sa3",
    "h2co_skew_ccpvdz_sa3_dw",
    "h6_631g_sa2",
    "h8_sto3g_sa3_polished",
    "h8_ring_sto3g_sa3_polished",
];

/// The four classes, and each one's place in PySCF's order.
const CLASSES: [(Class, usize); 4] = [
    (Class::Sijr, 3),
    (Class::Srsi, 4),
    (Class::Srs, 5),
    (Class::Sij, 6),
];

/// Against block2, hartree.
const BLOCK2: f64 = 1e-7;
/// A class in batches against itself whole: its energy, and its
/// amplitudes.
const BATCHED: f64 = 1e-13;
const AMPLITUDES: f64 = 1e-10;

fn data(dir: &str, name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(dir)
        .join(name)
}

/// `data`, row-major of extents `dims`, with out axis `k` its axis
/// `axes[k]`, row-major.
fn permuted(data: &[f64], dims: &[usize], axes: &[usize]) -> Vec<f64> {
    let rank = dims.len();
    let mut strides = vec![1; rank];
    for k in (0..rank.saturating_sub(1)).rev() {
        strides[k] = strides[k + 1] * dims[k + 1];
    }
    let out_dims: Vec<usize> = axes.iter().map(|&a| dims[a]).collect();
    let mut out = Vec::with_capacity(data.len());
    let mut index = vec![0; rank];
    for _ in 0..data.len() {
        let at: usize = (0..rank).map(|k| index[k] * strides[axes[k]]).sum();
        out.push(data[at]);
        for k in (0..rank).rev() {
            index[k] += 1;
            if index[k] < out_dims[k] {
                break;
            }
            index[k] = 0;
        }
    }
    out
}

/// The golden array `name` under `dir`, its shape and its elements
/// row-major; none when the case does not carry it.
fn golden(dir: &Path, name: &str) -> Option<(Vec<usize>, Vec<f64>)> {
    let path = dir.join(format!("{name}.npy"));
    if !path.exists() {
        return None;
    }
    let a = read_npy(&path).unwrap();
    // Fortran order is row-major over the reversed extents.
    let reversed: Vec<usize> = a.shape.iter().rev().copied().collect();
    let axes: Vec<usize> = (0..reversed.len()).rev().collect();
    Some((a.shape, permuted(&a.data, &reversed, &axes)))
}

fn must(dir: &Path, name: &str) -> (Vec<usize>, Vec<f64>) {
    golden(dir, name).unwrap_or_else(|| panic!("{dir:?} carries {name}"))
}

/// The golden B block `name`, `(L, x, y)`, laid out `[x][y][Q]`.
fn block(dir: &Path, name: &str) -> (Vec<usize>, Vec<f64>) {
    let (shape, data) = must(dir, name);
    (shape.clone(), permuted(&data, &shape, &[1, 2, 0]))
}

fn upload(budget: &Budget<'_>, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let len = values.len().max(1);
    let mut buf = budget.device::<f64>(0, len);
    let mut staged = budget.pinned::<f64>(0, len);
    staged[..values.len()].copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

/// The first `len` elements of `b`.
fn whole(b: &DeviceBuf<f64>, len: usize) -> Part<'_, f64> {
    part(b, 0, len)
}

/// The ledger on GPU 0, the libraries checked.
fn ledger() -> Ledger {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Ledger::new(caps, Backing::Real, vec![0], false)
}

fn card() -> (Ledger, std::sync::Mutex<GpuResources>) {
    (ledger(), GpuResources::new(0, 0))
}

/// dm3 of the case at `dir` by `fb_ci::rdm::rdm3`, over its CI vector and
/// `h2e` (physicist, `h2e[p, q, r, s] = (pr|qs)`), `n_act` orbitals and
/// `(n_α, n_β)` electrons, in tiles of at most 2048 determinants.
fn rdm3_of(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    dir: &Path,
    n: usize,
    (na, nb): (usize, usize),
) -> DeviceBuf<f64> {
    let stream = gpu.stream();
    let (alpha, beta) = (
        StringSet::new(n, na).unwrap(),
        StringSet::new(n, nb).unwrap(),
    );
    let mut at = Layout::new();
    let span_a = at.span(DeviceStringSet::staging_len(&alpha));
    let span_b = at.span(DeviceStringSet::staging_len(&beta));
    let tables = ledger();
    tables.budget("tables").scratch(0, Kind::Device, at.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let set = |span, s: &StringSet| {
        let mut copy = DeviceStringSet::new(lease.device(0, span), s);
        let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(s));
        drop(copy.upload(stream, s, staging).unwrap().sync().unwrap());
        copy
    };
    let (dev_a, dev_b) = (set(span_a, &alpha), set(span_b, &beta));
    let h2e = must(dir, "h2e").1;
    let eri: Vec<f64> = (0..n.pow(4))
        .map(|k| {
            let (t, u, v, w) = (k / n.pow(3), (k / (n * n)) % n, (k / n) % n, k % n);
            h2e[((t * n + v) * n + u) * n + w]
        })
        .collect();
    let (c, eri) = (
        upload(budget, stream, &must(dir, "ci").1),
        upload(budget, stream, &eri),
    );
    let n6 = n.pow(6);
    let mut out = [0; 3].map(|_| budget.device::<f64>(0, n6));
    let mut work = budget.device::<f64>(0, rdm3_scratch_len(n, 2048));
    let [dm3, f3ca, f3ac] = &mut out;
    rdm3(gpu, (&dev_a, &dev_b), &c, &eri, dm3, f3ca, f3ac, &mut work).unwrap();
    let [dm3, _, _] = out;
    dm3
}

/// One state's arrays on GPU 0.
struct State {
    counts: Counts,
    blocks: MoBlocks<DeviceBuf<f64>>,
    /// h1e, h2e, h1e_v_Sr, h1e_v_Si, h1e_v_Sir, dm1, dm2, dm3 and δ.
    arrays: [DeviceBuf<f64>; 9],
    e_core: Vec<f64>,
    e_virt: Vec<f64>,
}

impl State {
    /// The shared arrays from `dir`, the state's RDMs from `rdms`, dm3 by
    /// `rdm3` where `rdms` carries none.
    fn load(budget: &Budget<'_>, gpu: &GpuResources, dir: &Path, rdms: &Path) -> State {
        let stream = gpu.stream();
        let (aa_shape, aa) = block(dir, "B_aa");
        let (_, ca) = block(dir, "B_ca");
        let (_, va) = block(dir, "B_va");
        let (cv_shape, cv) = block(dir, "B_cv");
        let counts = Counts {
            aux: aa_shape[0],
            core: cv_shape[1],
            act: aa_shape[1],
            virt: cv_shape[2],
        };
        let n = counts.act;
        let vc = permuted(&cv, &[counts.core, counts.virt, counts.aux], &[1, 0, 2]);
        let blocks = MoBlocks {
            aa: upload(budget, stream, &aa),
            ca: upload(budget, stream, &ca),
            va: upload(budget, stream, &va),
            cv: upload(budget, stream, &cv),
            vc: upload(budget, stream, &vc),
        };
        let device = |at: &Path, name: &str| upload(budget, stream, &must(at, name).1);
        let identity: Vec<f64> = (0..n * n)
            .map(|k| if k / n == k % n { 1.0 } else { 0.0 })
            .collect();
        let dm3 = match golden(rdms, "dm3") {
            Some((_, dm3)) => upload(budget, stream, &dm3),
            None => {
                let doc: serde_json::Value = serde_json::from_str(
                    &std::fs::read_to_string(dir.join("../nevpt2_cases.json")).unwrap(),
                )
                .unwrap();
                let name = dir.file_name().unwrap().to_str().unwrap();
                let ne = &doc["cases"][name]["nelecas"];
                let count = |k: usize| usize::try_from(ne[k].as_u64().unwrap()).unwrap();
                rdm3_of(budget, gpu, dir, n, (count(0), count(1)))
            }
        };
        State {
            counts,
            blocks,
            arrays: [
                device(dir, "h1e"),
                device(dir, "h2e"),
                device(dir, "h1e_v_Sr"),
                device(dir, "h1e_v_Si"),
                device(dir, "h1e_v_Sir"),
                device(rdms, "dm1"),
                device(rdms, "dm2"),
                dm3,
                upload(budget, stream, &identity),
            ],
            e_core: must(dir, "e_core").1,
            e_virt: must(dir, "e_virt").1,
        }
    }

    /// The state's inputs; PC reads no f3ca or f3ac, so dm3 stands in.
    fn inputs(&self) -> EnergyInputs<'_> {
        let c = &self.counts;
        let n = c.act;
        let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, delta] = &self.arrays;
        EnergyInputs {
            h1e: whole(h1e, n * n),
            h2e: whole(h2e, n.pow(4)),
            h1e_v_sr: whole(sr, c.virt * n),
            h1e_v_si: whole(si, n * c.core),
            h1e_v_sir: whole(sir, c.virt * c.core),
            dm1: whole(dm1, n * n),
            dm2: whole(dm2, n.pow(4)),
            dm3: whole(dm3, n.pow(6)),
            f3ca: whole(dm3, n.pow(6)),
            f3ac: whole(dm3, n.pow(6)),
            delta: whole(delta, n * n),
            e_core: &self.e_core,
            e_virt: &self.e_virt,
        }
    }

    /// `class` at `batch`, over scratch and host ends of `scratch`'s
    /// doubles.
    fn run(
        &self,
        budget: &Budget<'_>,
        gpu: &GpuResources,
        class: Class,
        batch: Batch,
    ) -> ClassEnergy {
        let n = self.counts.act;
        let d = if matches!(class, Class::Sijr | Class::Srsi) {
            n
        } else {
            n * n
        };
        let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap();
        let (dev, pinned) = scratch(class, &self.counts, batch, lwork).unwrap();
        let mut work = budget.device::<f64>(0, dev.max(1));
        let mut info = budget.device::<i32>(0, 1);
        let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
        let mut host_info = Some(budget.pinned::<i32>(0, 1));
        class_energy(
            gpu,
            class,
            &self.counts,
            &self.blocks,
            &self.inputs(),
            batch,
            &mut host,
            &mut host_info,
            &mut work,
            &mut info,
        )
        .unwrap()
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn four_classes_are_block2s_whole_and_in_batches_of_three() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let dir = data("nevpt2", name);
        let state = State::load(&budget, &gpu, &dir, &dir);
        let block2 = must(&dir, "pc_class_energies").1;
        for (class, k) in CLASSES {
            let all = state.run(&budget, &gpu, class, Batch::Width(0));
            let in_three = state.run(&budget, &gpu, class, Batch::Width(3));
            let de = all.energy - block2[k];
            eprintln!(
                "{name} {class:?}: {:.12} ({de:.1e}), dropped {}, cut {:.1e}, kept {:.1e}",
                all.energy, all.dropped, all.cut, all.kept
            );
            assert!(de.abs() < BLOCK2, "{name} {class:?} is {de:e} off block2's");
            let be = in_three.energy - all.energy;
            assert_eq!(in_three.g.len(), all.g.len());
            let worst = in_three
                .g
                .iter()
                .zip(&all.g)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            eprintln!("{name} {class:?} batched: {be:.1e}, amplitudes {worst:.1e}");
            assert!(
                be.abs() < BATCHED,
                "{name} {class:?} in batches of three is {be:e} off itself"
            );
            assert_eq!(
                in_three.dropped, all.dropped,
                "{name} {class:?} in batches of three drops another count"
            );
            assert!(
                worst < AMPLITUDES,
                "{name} {class:?}'s amplitudes in batches of three are {worst:e} off"
            );
            // From the budget at its least: a batch of one.
            let least = state.run(&budget, &gpu, class, Batch::Budget);
            let le = least.energy - all.energy;
            eprintln!("{name} {class:?} from the least budget: {le:.1e}");
            assert!(
                le.abs() < BATCHED && least.dropped == all.dropped,
                "{name} {class:?} from the least budget is {le:e} off itself"
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn four_classes_cut_the_qd_goldens_dropped_counts() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    for name in QD_CASES {
        let dir = data("qd_nevpt2", name);
        let (shape, block2) = must(&dir, "pc_class_energies");
        let dropped = must(&dir, "pc_dropped").1;
        for root in 0..shape[0] {
            let rdms = dir.join(format!("pair_{root}_{root}"));
            let state = State::load(&budget, &gpu, &dir, &rdms);
            for (class, k) in CLASSES {
                let got = state.run(&budget, &gpu, class, Batch::Width(0));
                let (want, cut) = (block2[root * 8 + k], dropped[root * 8 + k]);
                let de = got.energy - want;
                eprintln!(
                    "{name} root {root} {class:?}: {:.12} ({de:.1e}), dropped {} (block2's {cut})",
                    got.energy, got.dropped
                );
                assert!(
                    de.abs() < BLOCK2,
                    "{name} root {root} {class:?} is {de:e} off block2's"
                );
                assert_eq!(
                    got.dropped as f64, cut,
                    "{name} root {root} {class:?} drops another count"
                );
            }
        }
    }
}
