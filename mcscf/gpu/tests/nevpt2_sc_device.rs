//! `fb_mcscf::nevpt2::sc`'s five classes that read dm1 and dm2 at most in
//! their tables, Sijrs, Sijr, Srsi, Srs and Sij, on GPU 0 (tier 4), from
//! each `nevpt2/` case's golden B blocks, RDMs, active integrals and
//! orbital energies (`mcscf/gpu/tests/data/README.md`, "`nevpt2/`"):
//!
//! - **Each class whole against PySCF's** `class_norms` and
//!   `class_energies`, within 1e-7 hartree: the goldens' own agreement
//!   with PySCF's DF-NEVPT2 (the generator holds its class functions over
//!   these very arrays to the kernel at 1e-12, so the bar is the issue's,
//!   far above one run's rounding over sums of ~10⁵ terms).
//! - **Each class in batches of three against itself whole**, norm and
//!   energy within 1e-13 and every amplitude within 1e-10: the same
//!   elementwise finish over slabs whose elements differ by a gemm's
//!   blocking alone, the sums reassociated; an amplitude is
//!   `−1 / (Δ + H/N)`, whose quotient can carry a small N's rounding.
//!
//! Srs and Sij read dm3, which the goldens carry up to CAS(8,8); on the
//! two CAS(10,10) cases it is `fb_ci::rdm::rdm3`'s of the golden CI vector
//! (within 1e-10 of PySCF's on each element, `fb-ci`'s
//! `tests/rdm3_device.rs`), in tiles of at most 2048 determinants.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::path::{Path, PathBuf};

use fb_ci::rdm::{rdm3, rdm3_scratch_len};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Kind, Layout, Ledger};
use fb_core_gpu::device::{GpuResources, Stream, part};
use fb_io::npy::read_npy;
use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
use fb_mcscf::nevpt2::sc::{Class, ClassEnergy, EnergyInputs, class_energy, scratch};

/// Every case of `nevpt2/`.
const CASES: [&str; 5] = [
    "n2_ccpvdz_cas44_df",
    "n2_ccpvdz_cas44_casscf_df",
    "n2_ccpvdz_cas88_df",
    "n2_ccpvdz_cas1010_df",
    "n2_ccpvtz_cas1010_df",
];

/// Each class and its index in PySCF's order (Sr, Si, Sijrs, Sijr, Srsi,
/// Srs, Sij, Sir).
const CLASSES: [(Class, usize); 5] = [
    (Class::Sijrs, 2),
    (Class::Sijr, 3),
    (Class::Srsi, 4),
    (Class::Srs, 5),
    (Class::Sij, 6),
];

/// Against PySCF, hartree.
const PYSCF: f64 = 1e-7;
/// A class in batches against itself whole: its norm and energy, and its
/// amplitudes.
const BATCHED: f64 = 1e-13;
const AMPLITUDES: f64 = 1e-10;

fn case(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/nevpt2")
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

/// The golden array `name` of the case at `dir`, its shape and its
/// elements row-major; none when the case does not carry it.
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
fn whole(b: &DeviceBuf<f64>, len: usize) -> fb_core_gpu::device::Part<'_, f64> {
    part(b, 0, len)
}

/// dm3 of the case at `dir` by `fb_ci::rdm::rdm3`, over its CI vector and
/// `h2e` (physicist, `h2e[p, q, r, s] = (pr|qs)`), `n_act` orbitals and
/// `(n_α, n_β)` electrons.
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
    let len = rdm3_scratch_len(n, 2048);
    let mut work = budget.device::<f64>(0, len);
    let [dm3, f3ca, f3ac] = &mut out;
    rdm3(gpu, (&dev_a, &dev_b), &c, &eri, dm3, f3ca, f3ac, &mut work).unwrap();
    let [dm3, _, _] = out;
    dm3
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

#[test]
#[ignore = "tier 4: needs a GPU"]
fn five_classes_are_pyscfs_whole_and_in_batches_of_three() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    for name in CASES {
        let dir = case(name);
        let (aa_shape, aa) = block(&dir, "B_aa");
        let (_, ca) = block(&dir, "B_ca");
        let (_, va) = block(&dir, "B_va");
        let (cv_shape, cv) = block(&dir, "B_cv");
        let counts = Counts {
            aux: aa_shape[0],
            core: cv_shape[1],
            act: aa_shape[1],
            virt: cv_shape[2],
        };
        let n = counts.act;
        let vc = permuted(&cv, &[counts.core, counts.virt, counts.aux], &[1, 0, 2]);
        let blocks = MoBlocks {
            aa: upload(&budget, stream, &aa),
            ca: upload(&budget, stream, &ca),
            va: upload(&budget, stream, &va),
            cv: upload(&budget, stream, &cv),
            vc: upload(&budget, stream, &vc),
        };
        let device = |name: &str| upload(&budget, stream, &must(&dir, name).1);
        let (h1e, h2e) = (device("h1e"), device("h2e"));
        let (sr, si, sir) = (device("h1e_v_Sr"), device("h1e_v_Si"), device("h1e_v_Sir"));
        let (dm1, dm2) = (device("dm1"), device("dm2"));
        let dm3 = match golden(&dir, "dm3") {
            Some((_, golden)) => upload(&budget, stream, &golden),
            None => {
                let doc: serde_json::Value = serde_json::from_str(
                    &std::fs::read_to_string(dir.join("../nevpt2_cases.json")).unwrap(),
                )
                .unwrap();
                let ne = &doc["cases"][name]["nelecas"];
                let count = |k: usize| usize::try_from(ne[k].as_u64().unwrap()).unwrap();
                let started = std::time::Instant::now();
                let dm3 = rdm3_of(&budget, &gpu, &dir, n, (count(0), count(1)));
                eprintln!("{name}: dm3 by rdm3, {:.1?}", started.elapsed());
                dm3
            }
        };
        let identity: Vec<f64> = (0..n * n)
            .map(|k| if k / n == k % n { 1.0 } else { 0.0 })
            .collect();
        let delta = upload(&budget, stream, &identity);
        let e_core = must(&dir, "e_core").1;
        let e_virt = must(&dir, "e_virt").1;
        let inputs = EnergyInputs {
            h1e: whole(&h1e, n * n),
            h2e: whole(&h2e, n.pow(4)),
            h1e_v_sr: whole(&sr, counts.virt * n),
            h1e_v_si: whole(&si, n * counts.core),
            h1e_v_sir: whole(&sir, counts.virt * counts.core),
            dm1: whole(&dm1, n * n),
            dm2: whole(&dm2, n.pow(4)),
            dm3: whole(&dm3, n.pow(6)),
            f3ca: whole(&dm3, 0),
            f3ac: whole(&dm3, 0),
            delta: whole(&delta, n * n),
            e_core: &e_core,
            e_virt: &e_virt,
        };
        let norms = must(&dir, "class_norms").1;
        let energies = must(&dir, "class_energies").1;

        for (class, k) in CLASSES {
            let run = |width: usize| -> ClassEnergy {
                let (dev, pinned) = scratch(class, &counts, width).unwrap();
                let mut work = budget.device::<f64>(0, dev.max(1));
                let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
                class_energy(
                    &gpu, class, &counts, &blocks, &inputs, width, &mut host, &mut work,
                )
                .unwrap()
            };
            let all = run(0);
            let (dn, de) = (all.norm - norms[k], all.energy - energies[k]);
            eprintln!(
                "{name} {class:?}: norm {:.12} ({dn:.1e}), energy {:.12} ({de:.1e})",
                all.norm, all.energy
            );
            assert!(
                dn.abs() < PYSCF,
                "{name} {class:?}'s norm is {dn:e} off PySCF's"
            );
            assert!(
                de.abs() < PYSCF,
                "{name} {class:?}'s energy is {de:e} off PySCF's"
            );

            let three = run(3);
            let (bn, be) = (three.norm - all.norm, three.energy - all.energy);
            assert!(
                bn.abs() < BATCHED && be.abs() < BATCHED,
                "{name} {class:?} in batches of three is {bn:e}, {be:e} off itself whole"
            );
            assert_eq!(three.amplitudes.len(), all.amplitudes.len());
            let worst = three
                .amplitudes
                .iter()
                .zip(&all.amplitudes)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            eprintln!("{name} {class:?} batched: {bn:.1e}, {be:.1e}, amplitudes {worst:.1e}");
            assert!(
                worst < AMPLITUDES,
                "{name} {class:?}'s amplitudes in batches of three are {worst:e} off"
            );
        }
    }
}
