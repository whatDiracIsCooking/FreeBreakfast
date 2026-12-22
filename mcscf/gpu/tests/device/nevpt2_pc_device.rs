//! `fb_mcscf::nevpt2::pc`'s eight classes on GPU 0 (tier 4), from golden
//! B blocks, RDMs, active integrals and orbital energies
//! (`mcscf/gpu/tests/data/README.md`, "`nevpt2/`" and "`qd_nevpt2/`"):
//!
//! - **Each class and the total against block2's** `pc_class_energies`
//!   and `e_pc_total` on the eight `nevpt2/` cases, the water cation's
//!   doublet and methylene's triplet (N_α ≠ N_β) among them, within 1e-7
//!   hartree:
//!   the goldens' own agreement with the fitted reference
//!   (`docs/nevpt2.md`, "The bars"), far above one run's rounding through
//!   two eigensolves of order at most `n_act³`. dm3, f3ca and f3ac are the
//!   golden ones up to CAS(8,8), `fb_ci::rdm::rdm3`'s of the golden CI
//!   vector past it (within 1e-10 of PySCF's on each element, `fb-ci`'s
//!   `tests/rdm3_device.rs`).
//! - **Each class in batches of three against itself whole**: the energy
//!   within 1e-13, the same dropped count, and every amplitude within
//!   1e-10; and from the budget at its least, a batch of one, the energy
//!   within 1e-13 and the same count. The solve is the same, and the
//!   slabs' elements differ by a gemm's blocking alone, so only the sum
//!   over the tuples reassociates; an amplitude `y / (λ + Δ)` carries its
//!   denominator's conditioning.
//! - **The generator's dropped counts**: the `nevpt2/` cases record none,
//!   so the cut is held to `qd_nevpt2/`'s `pc_dropped`, each root's own
//!   metrics' cut counts, on its nine cases, the two open-shell SA-3s
//!   among them, every root from its own
//!   `pair_I_I` RDMs, with the energies to block2's `pc_class_energies`
//!   at the same 1e-7 hartree.
//! - **An active rotation**: every input with an active index rotated by
//!   one random orthogonal U gives each class back within 1e-12 hartree
//!   with the same dropped counts, on CAS(4,4) and CAS(8,8): a congruence
//!   of the pencil (K, S), so the rotation reaches the energies only
//!   through two eigensolves' rounding.
//! - **The refusals**: a zeroed state's RDMs are `Numerical` naming Sr,
//!   whose metric is then zero; Sr with every virtual at −1000 Eh, every
//!   denominator negative, is accepted (no sign test), and with every
//!   virtual put at one mode's pole, or just beside it, is `Numerical`
//!   naming Sr for the round-off denominator and the intruder; a floor
//!   raised past the smallest kept mode drops more, none kept under it.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::path::{Path, PathBuf};

use fb_ci::rdm::{Parity, rdm3, rdm3_scratch_len};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Kind, Layout, Ledger};
use fb_core_gpu::device::{GpuResources, Part, Stream, part, syevd_lwork};
use fb_io::npy::read_npy;
use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
use fb_mcscf::nevpt2::pc::{
    ClassEnergies, ClassEnergy, class_energies, class_energies_scratch, class_energy, scratch,
};
use fb_mcscf::nevpt2::sc::{Batch, Class, EnergyInputs};

/// Every case of `nevpt2/`, the largest last. Stretched water's CAS(2,2) is
/// the one whose Srs and Sij are one-function classes (two active electrons,
/// two active holes); the water cation's CAS(5,4) doublet and methylene's
/// CAS(6,5) triplet are the open shells, N_α ≠ N_β.
const CASES: [&str; 8] = [
    "h2o_stretched_ccpvdz_cas22_df",
    "n2_ccpvdz_cas44_df",
    "n2_ccpvdz_cas44_casscf_df",
    "n2_ccpvdz_cas88_df",
    "n2_ccpvdz_cas1010_df",
    "h2o_cation_ccpvdz_cas54",
    "ch2_triplet_ccpvdz_cas65",
    "n2_ccpvtz_cas1010_df",
];

/// Every case of `qd_nevpt2/`, the skew water cation's doublet and
/// methylene's triplet the open shells.
const QD_CASES: [&str; 9] = [
    "h2co_ccpvdz_sa2",
    "h2co_ccpvdz_sa2_weighted",
    "h2co_skew_ccpvdz_sa3",
    "h2co_skew_ccpvdz_sa3_dw",
    "h6_631g_sa2",
    "h8_sto3g_sa3_polished",
    "h8_ring_sto3g_sa3_polished",
    "h2o_skew_cation_sto3g_sa3",
    "ch2_triplet_sto3g_sa3",
];

/// Against block2, hartree.
const BLOCK2: f64 = 1e-7;
/// A class in batches against itself whole: its energy, and its
/// amplitudes.
const BATCHED: f64 = 1e-13;
const AMPLITUDES: f64 = 1e-10;
/// A class under an active rotation against itself, hartree.
const ROTATED: f64 = 1e-12;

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

/// The case at `dir`'s `(n_α, n_β)`, from `nevpt2_cases.json` or, an open
/// shell, `nevpt2_open_shell.json`.
fn nelecas(dir: &Path) -> (usize, usize) {
    let name = dir.file_name().unwrap().to_str().unwrap();
    ["nevpt2_cases.json", "nevpt2_open_shell.json"]
        .iter()
        .find_map(|file| {
            let text = std::fs::read_to_string(dir.join("..").join(file)).unwrap();
            let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
            let ne = doc["cases"][name]["nelecas"].as_array()?.clone();
            let count = |k: usize| usize::try_from(ne[k].as_u64().unwrap()).unwrap();
            Some((count(0), count(1)))
        })
        .unwrap_or_else(|| panic!("no nelecas for {name}"))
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

/// dm3, f3ca and f3ac of the case at `dir` by `fb_ci::rdm::rdm3`, over its
/// CI vector and `h2e` (physicist, `h2e[p, q, r, s] = (pr|qs)`), `n_act`
/// orbitals and `(n_α, n_β)` electrons, in tiles of at most 2048
/// determinants.
fn rdm3_of(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    dir: &Path,
    n: usize,
    (na, nb): (usize, usize),
) -> [DeviceBuf<f64>; 3] {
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
    let mut work = budget.device::<f64>(
        0,
        rdm3_scratch_len(n, alpha.count() * beta.count(), 2048, Parity::None),
    );
    let [dm3, f3ca, f3ac] = &mut out;
    rdm3(
        gpu,
        (&dev_a, &dev_b),
        (&c, Parity::None),
        &eri,
        dm3,
        f3ca,
        f3ac,
        &mut work,
    )
    .unwrap();
    out
}

/// One state's arrays on the host, row-major; the RDMs of rank three
/// none where the case carries none.
#[derive(Clone)]
struct Host {
    counts: Counts,
    /// B_aa, B_ca, B_va, B_cv and B_vc, `[x][y][Q]`.
    blocks: [Vec<f64>; 5],
    /// h1e, h2e, h1e_v_Sr, h1e_v_Si, h1e_v_Sir, dm1 and dm2.
    arrays: [Vec<f64>; 7],
    /// dm3, f3ca and f3ac.
    rdm3: Option<[Vec<f64>; 3]>,
    e_core: Vec<f64>,
    e_virt: Vec<f64>,
}

impl Host {
    /// The shared arrays from `dir`, the state's RDMs from `rdms`.
    fn load(dir: &Path, rdms: &Path) -> Host {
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
        let vc = permuted(&cv, &[counts.core, counts.virt, counts.aux], &[1, 0, 2]);
        let rdm3 =
            golden(rdms, "dm3").map(|(_, dm3)| [dm3, must(rdms, "f3ca").1, must(rdms, "f3ac").1]);
        Host {
            counts,
            blocks: [aa, ca, va, cv, vc],
            arrays: [
                must(dir, "h1e").1,
                must(dir, "h2e").1,
                must(dir, "h1e_v_Sr").1,
                must(dir, "h1e_v_Si").1,
                must(dir, "h1e_v_Sir").1,
                must(rdms, "dm1").1,
                must(rdms, "dm2").1,
            ],
            rdm3,
            e_core: must(dir, "e_core").1,
            e_virt: must(dir, "e_virt").1,
        }
    }

    /// Every array with an active index rotated by the orthogonal `u`,
    /// `n_act × n_act` row-major: each active index `p` of a tensor taken
    /// to `Σ_q u[q, p] T[.., q, ..]`.
    fn rotated(&self, u: &[f64]) -> Host {
        let c = &self.counts;
        let (n, aux) = (c.act, c.aux);
        let rot = |t: &[f64], dims: &[usize], axes: &[usize]| {
            axes.iter()
                .fold(t.to_vec(), |t, &axis| rotate_axis(&t, dims, axis, u))
        };
        let [aa, ca, va, cv, vc] = &self.blocks;
        let [h1e, h2e, sr, si, sir, dm1, dm2] = &self.arrays;
        let all = [n; 6];
        Host {
            counts: *c,
            blocks: [
                rot(aa, &[n, n, aux], &[0, 1]),
                rot(ca, &[c.core, n, aux], &[1]),
                rot(va, &[c.virt, n, aux], &[1]),
                cv.clone(),
                vc.clone(),
            ],
            arrays: [
                rot(h1e, &all[..2], &[0, 1]),
                rot(h2e, &all[..4], &[0, 1, 2, 3]),
                rot(sr, &[c.virt, n], &[1]),
                rot(si, &[n, c.core], &[0]),
                sir.clone(),
                rot(dm1, &all[..2], &[0, 1]),
                rot(dm2, &all[..4], &[0, 1, 2, 3]),
            ],
            rdm3: self
                .rdm3
                .as_ref()
                .map(|r| r.clone().map(|t| rot(&t, &all, &[0, 1, 2, 3, 4, 5]))),
            e_core: self.e_core.clone(),
            e_virt: self.e_virt.clone(),
        }
    }

    /// The state with every RDM zero.
    fn zeroed(&self) -> Host {
        let mut out = self.clone();
        for a in &mut out.arrays[5..] {
            a.fill(0.0);
        }
        if let Some(r) = &mut out.rdm3 {
            for a in r {
                a.fill(0.0);
            }
        }
        out
    }
}

/// `t`, row-major of extents `dims`, with axis `axis` taken to
/// `Σ_q u[q, p] t[.., q, ..]`.
fn rotate_axis(t: &[f64], dims: &[usize], axis: usize, u: &[f64]) -> Vec<f64> {
    let n = dims[axis];
    let inner: usize = dims[axis + 1..].iter().product();
    let outer: usize = dims[..axis].iter().product();
    let mut out = vec![0.0; t.len()];
    for o in 0..outer {
        for p in 0..n {
            for q in 0..n {
                let c = u[q * n + p];
                let (to, from) = ((o * n + p) * inner, (o * n + q) * inner);
                for k in 0..inner {
                    out[to + k] += c * t[from + k];
                }
            }
        }
    }
    out
}

/// A random orthogonal `n × n`, row-major: Gram–Schmidt over a seeded
/// generator's columns.
fn random_orthogonal(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let mut cols: Vec<Vec<f64>> = Vec::new();
    while cols.len() < n {
        let mut v: Vec<f64> = (0..n).map(|_| next()).collect();
        for _ in 0..2 {
            for c in &cols {
                let dot: f64 = v.iter().zip(c).map(|(a, b)| a * b).sum();
                v.iter_mut().zip(c).for_each(|(a, b)| *a -= dot * b);
            }
        }
        let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        cols.push(v.iter().map(|a| a / norm).collect());
    }
    (0..n * n).map(|k| cols[k % n][k / n]).collect()
}

/// One state's arrays on GPU 0.
struct State {
    counts: Counts,
    blocks: MoBlocks<DeviceBuf<f64>>,
    /// h1e, h2e, h1e_v_Sr, h1e_v_Si, h1e_v_Sir, dm1, dm2, dm3, f3ca, f3ac
    /// and δ.
    arrays: [DeviceBuf<f64>; 11],
    e_core: Vec<f64>,
    e_virt: Vec<f64>,
}

impl State {
    /// `host` on GPU 0, dm3, f3ca and f3ac by `rdm3` from the case at
    /// `dir` where `host` carries none.
    fn upload(budget: &Budget<'_>, gpu: &GpuResources, dir: &Path, host: &Host) -> State {
        let stream = gpu.stream();
        let counts = host.counts;
        let n = counts.act;
        let up = |v: &Vec<f64>| upload(budget, stream, v);
        let [aa, ca, va, cv, vc] = &host.blocks;
        let blocks = MoBlocks {
            aa: up(aa),
            ca: up(ca),
            va: up(va),
            cv: up(cv),
            vc: up(vc),
        };
        let identity: Vec<f64> = (0..n * n)
            .map(|k| if k / n == k % n { 1.0 } else { 0.0 })
            .collect();
        let [dm3, f3ca, f3ac] = match &host.rdm3 {
            Some(r) => r.each_ref().map(up),
            None => rdm3_of(budget, gpu, dir, n, nelecas(dir)),
        };
        let [h1e, h2e, sr, si, sir, dm1, dm2] = host.arrays.each_ref().map(up);
        State {
            counts,
            blocks,
            arrays: [
                h1e,
                h2e,
                sr,
                si,
                sir,
                dm1,
                dm2,
                dm3,
                f3ca,
                f3ac,
                upload(budget, stream, &identity),
            ],
            e_core: host.e_core.clone(),
            e_virt: host.e_virt.clone(),
        }
    }

    fn load(budget: &Budget<'_>, gpu: &GpuResources, dir: &Path, rdms: &Path) -> State {
        State::upload(budget, gpu, dir, &Host::load(dir, rdms))
    }

    /// The state's inputs.
    fn inputs(&self) -> EnergyInputs<'_> {
        let c = &self.counts;
        let n = c.act;
        let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac, delta] = &self.arrays;
        EnergyInputs {
            h1e: whole(h1e, n * n),
            h2e: whole(h2e, n.pow(4)),
            h1e_v_sr: whole(sr, c.virt * n),
            h1e_v_si: whole(si, n * c.core),
            h1e_v_sir: whole(sir, c.virt * c.core),
            dm1: whole(dm1, n * n),
            dm2: whole(dm2, n.pow(4)),
            dm3: whole(dm3, n.pow(6)),
            f3ca: whole(f3ca, n.pow(6)),
            f3ac: whole(f3ac, n.pow(6)),
            delta: whole(delta, n * n),
            e_core: &self.e_core,
            e_virt: &self.e_virt,
        }
    }

    /// syevd's work at every order up to the largest basis.
    fn lwork(&self, gpu: &GpuResources) -> usize {
        let n = self.counts.act;
        syevd_lwork(1..=n.pow(3).max(2 * n * n), |k| gpu.syevd_lwork(k)).unwrap()
    }

    /// `class` of `inputs` at `batch` and `floor`, over scratch and host
    /// ends of `scratch`'s doubles.
    fn run(
        &self,
        budget: &Budget<'_>,
        gpu: &GpuResources,
        inputs: &EnergyInputs<'_>,
        class: Class,
        (batch, floor): (Batch, f64),
    ) -> Result<ClassEnergy> {
        let (dev, pinned) = scratch(class, &self.counts, batch, self.lwork(gpu))?;
        let mut work = budget.device::<f64>(0, dev.max(1));
        let mut info = budget.device::<i32>(0, 1);
        let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
        let mut host_info = Some(budget.pinned::<i32>(0, 1));
        class_energy(
            gpu,
            class,
            &self.counts,
            &self.blocks,
            inputs,
            batch,
            floor,
            &mut host,
            &mut host_info,
            &mut work,
            &mut info,
        )
    }

    /// The eight classes, whole, at the round-off cut.
    fn all(&self, budget: &Budget<'_>, gpu: &GpuResources) -> Result<ClassEnergies> {
        let batch = Batch::Width(0);
        let (dev, pinned) = class_energies_scratch(&self.counts, batch, self.lwork(gpu))?;
        let mut work = budget.device::<f64>(0, dev.max(1));
        let mut info = budget.device::<i32>(0, 1);
        let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
        let mut host_info = Some(budget.pinned::<i32>(0, 1));
        class_energies(
            gpu,
            &self.counts,
            &self.blocks,
            &self.inputs(),
            batch,
            0.0,
            &mut host,
            &mut host_info,
            &mut work,
            &mut info,
        )
    }
}

/// `result`'s error, which must be `Numerical` and name `class`.
fn refused(what: &str, result: Result<ClassEnergy>, class: &str) -> Error {
    let error = result.expect_err(what);
    assert_eq!(error.kind, ErrorKind::Numerical, "{what}: {error}");
    assert!(
        error.to_string().contains(class),
        "{what}: {error} names no {class}"
    );
    error
}

/// Slow: `nevpt2_qd_device.rs`'s
/// `pc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn eight_classes_are_block2s_whole_and_in_batches_of_three() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let dir = data("nevpt2", name);
        let state = State::load(&budget, &gpu, &dir, &dir);
        let inputs = state.inputs();
        let block2 = must(&dir, "pc_class_energies").1;
        let total = must(&dir, "e_pc_total").1[0];
        let every = state.all(&budget, &gpu).unwrap();
        let dt = every.total - total;
        eprintln!("{name} total: {:.12} ({dt:.1e})", every.total);
        assert!(dt.abs() < BLOCK2, "{name}'s total is {dt:e} off block2's");
        for (k, (class, all)) in Class::ALL.into_iter().zip(&every.classes).enumerate() {
            let in_three = state
                .run(&budget, &gpu, &inputs, class, (Batch::Width(3), 0.0))
                .unwrap();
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
            let least = state
                .run(&budget, &gpu, &inputs, class, (Batch::Budget, 0.0))
                .unwrap();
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
fn eight_classes_cut_the_qd_goldens_dropped_counts() {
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
            let every = state.all(&budget, &gpu).unwrap();
            let want_total: f64 = block2[root * 8..root * 8 + 8].iter().sum();
            let dt = every.total - want_total;
            assert!(
                dt.abs() < BLOCK2,
                "{name} root {root}'s total is {dt:e} off block2's"
            );
            for (k, (class, got)) in Class::ALL.into_iter().zip(&every.classes).enumerate() {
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

#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_active_rotation_gives_every_class_back() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    for (name, seed) in [("n2_ccpvdz_cas44_df", 44), ("n2_ccpvdz_cas88_df", 88)] {
        let dir = data("nevpt2", name);
        let host = Host::load(&dir, &dir);
        let u = random_orthogonal(host.counts.act, seed);
        let plain = State::upload(&budget, &gpu, &dir, &host)
            .all(&budget, &gpu)
            .unwrap();
        let turned = State::upload(&budget, &gpu, &dir, &host.rotated(&u))
            .all(&budget, &gpu)
            .unwrap();
        for (class, (a, b)) in Class::ALL
            .into_iter()
            .zip(plain.classes.iter().zip(&turned.classes))
        {
            let de = b.energy - a.energy;
            eprintln!(
                "{name} {class:?} rotated: {de:.1e}, dropped {} and {}",
                a.dropped, b.dropped
            );
            assert!(de.abs() < ROTATED, "{name} {class:?} rotated is {de:e} off");
            assert_eq!(
                a.dropped, b.dropped,
                "{name} {class:?} rotated drops another count"
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_zeroed_states_rdms_are_refused_naming_sr() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    let dir = data("nevpt2", "n2_ccpvdz_cas44_df");
    let state = State::upload(&budget, &gpu, &dir, &Host::load(&dir, &dir).zeroed());
    let error = state
        .all(&budget, &gpu)
        .expect_err("a zeroed state is refused");
    eprintln!("zeroed: {error}");
    assert_eq!(error.kind, ErrorKind::Numerical, "{error}");
    assert!(error.to_string().contains("Sr"), "{error} names no Sr");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn poles_are_refused_and_signs_are_not() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    let dir = data("nevpt2", "n2_ccpvdz_cas44_df");
    let state = State::load(&budget, &gpu, &dir, &dir);
    let nv = state.counts.virt;
    let at = |v: f64| vec![v; nv];
    let sr = |e_virt: &[f64], floor: f64| {
        let inputs = EnergyInputs {
            e_virt,
            ..state.inputs()
        };
        state.run(&budget, &gpu, &inputs, Class::Sr, (Batch::Width(0), floor))
    };

    // Every virtual at −1000 Eh: every denominator negative, accepted,
    // and the energy positive.
    let low = sr(&at(-1000.0), 0.0).unwrap();
    eprintln!("Sr at −1000 Eh: {:.6e}", low.energy);
    assert!(
        low.energy > 0.0,
        "Sr below its reference is {:e}",
        low.energy
    );

    // λ from the amplitudes at two shifts, every virtual at 10 Eh and at
    // 11: g = y / (λ + 10) and y / (λ + 11), so λ + 10 = g₁₁ / (g₁₀ − g₁₁);
    // the largest amplitude's tuple and mode.
    let (g10, g11) = (sr(&at(10.0), 0.0).unwrap(), sr(&at(11.0), 0.0).unwrap());
    let m = g10.g.len() / nv;
    let t = (0..g11.g.len())
        .max_by(|&a, &b| g11.g[a].abs().total_cmp(&g11.g[b].abs()))
        .unwrap();
    let lambda = g11.g[t] / (g10.g[t] - g11.g[t]) - 10.0;
    let y = g11.g[t] * (lambda + 11.0);
    eprintln!(
        "Sr's mode {} of virtual {}: λ {lambda:.15e}, y {y:.3e}",
        t % m,
        t / m
    );
    let error = refused("a pole at round-off", sr(&at(-lambda), 0.0), "Sr");
    eprintln!("at the pole: {error}");
    assert!(error.to_string().contains("round-off"), "{error}");
    let beside = 1e-3 * y.abs();
    let error = refused("an intruder", sr(&at(beside - lambda), 0.0), "Sr");
    eprintln!("beside the pole: {error}");
    assert!(error.to_string().contains("intruder"), "{error}");

    // A floor above the round-off cut's smallest kept mode (9e-4 of the
    // largest) drops more, and keeps none under it.
    let plain = sr(&state.e_virt, 0.0).unwrap();
    let raised = sr(&state.e_virt, 1e-2).unwrap();
    eprintln!(
        "Sr dropped {} at the round-off cut (kept {:.1e}), {} at 1e-2 (kept {:.1e})",
        plain.dropped, plain.kept, raised.dropped, raised.kept
    );
    assert!(plain.kept < 1e-2 && raised.dropped > plain.dropped && raised.kept > 1e-2);
}
