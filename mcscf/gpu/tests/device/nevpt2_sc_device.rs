//! `fb_mcscf::nevpt2::sc`'s eight classes on GPU 0 (tier 4), from each
//! `nevpt2/` case's golden B blocks, RDMs, active integrals and orbital
//! energies (`mcscf/gpu/tests/data/README.md`, "`nevpt2/`"):
//!
//! - **Each class and the total against PySCF's** `class_norms`,
//!   `class_energies` and `e_nevpt2_total`, whole and in batches of
//!   three, within 1e-7 hartree: the goldens' own agreement with PySCF's
//!   DF-NEVPT2 (the generator holds its class functions over these very
//!   arrays to the kernel at 1e-12, so the bar is the issue's, far above
//!   one run's rounding over sums of ~10⁶ terms). Once with the golden
//!   3-RDMs (dm3, f3ca, f3ac), which the cases carry up to CAS(8,8), and
//!   once on every case with `fb_ci::rdm::rdm3`'s of the golden CI vector
//!   in their place (within 1e-10 of PySCF's on each element, `fb-ci`'s
//!   `tests/rdm3_device.rs`), in tiles of at most 2048 determinants. The
//!   water cation's doublet and methylene's triplet are among the cases:
//!   the classes are spin-free over spin-summed RDMs, and `rdm3` there
//!   runs at N_α ≠ N_β.
//! - **Each class in batches of three against itself whole**, norm and
//!   energy within 1e-13 and every amplitude within 1e-10: the same
//!   elementwise finish over slabs whose elements differ by a gemm's
//!   blocking alone, the sums reassociated; an amplitude is
//!   `−1 / (Δ + H/N)`, whose quotient can carry a small N's rounding.
//! - **The footprint and the budget** on the largest case, cc-pVTZ
//!   CAS(10,10): `class_energies_scratch` bounds the scratch and the host
//!   end a whole run writes, read off a sentinel past it; and each class
//!   whose least is below its whole-extent footprint, run from the
//!   budget at the midpoint of the two, and all eight from the budget at
//!   their least, give the whole run's norms and energies within 1e-13.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::path::{Path, PathBuf};

use fb_ci::rdm::{Parity, rdm3, rdm3_scratch_len};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Kind, Layout, Ledger};
use fb_core_gpu::device::{GpuResources, Stream, part};
use fb_io::npy::read_npy;
use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
use fb_mcscf::nevpt2::sc::{
    Batch, Class, ClassEnergies, EnergyInputs, class_energies, class_energies_scratch,
    class_energy, scratch,
};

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

/// dm3, f3ca and f3ac of the case at `dir` by `fb_ci::rdm::rdm3`, over its CI vector and
/// `h2e` (physicist, `h2e[p, q, r, s] = (pr|qs)`), `n_act` orbitals and
/// `(n_α, n_β)` electrons.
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
    let len = rdm3_scratch_len(n, alpha.count() * beta.count(), 2048);
    let mut work = budget.device::<f64>(0, len);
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

/// One case's arrays on GPU 0, and PySCF's answers.
struct Case {
    counts: Counts,
    blocks: MoBlocks<DeviceBuf<f64>>,
    /// h1e, h2e, h1e_v_Sr, h1e_v_Si, h1e_v_Sir, dm1, dm2 and δ.
    arrays: [DeviceBuf<f64>; 8],
    /// The golden dm3, f3ca and f3ac, where the case carries them.
    golden: Option<[DeviceBuf<f64>; 3]>,
    /// rdm3's.
    built: [DeviceBuf<f64>; 3],
    e_core: Vec<f64>,
    e_virt: Vec<f64>,
    norms: Vec<f64>,
    energies: Vec<f64>,
    total: f64,
}

impl Case {
    fn load(budget: &Budget<'_>, gpu: &GpuResources, name: &str) -> Case {
        let stream = gpu.stream();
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
            aa: upload(budget, stream, &aa),
            ca: upload(budget, stream, &ca),
            va: upload(budget, stream, &va),
            cv: upload(budget, stream, &cv),
            vc: upload(budget, stream, &vc),
        };
        let device = |name: &str| upload(budget, stream, &must(&dir, name).1);
        let identity: Vec<f64> = (0..n * n)
            .map(|k| if k / n == k % n { 1.0 } else { 0.0 })
            .collect();
        let arrays = [
            device("h1e"),
            device("h2e"),
            device("h1e_v_Sr"),
            device("h1e_v_Si"),
            device("h1e_v_Sir"),
            device("dm1"),
            device("dm2"),
            upload(budget, stream, &identity),
        ];
        let golden = golden(&dir, "dm3").map(|_| ["dm3", "f3ca", "f3ac"].map(device));
        let started = std::time::Instant::now();
        let built = rdm3_of(budget, gpu, &dir, n, nelecas(&dir));
        eprintln!(
            "{name}: dm3, f3ca and f3ac by rdm3, {:.1?}",
            started.elapsed()
        );
        Case {
            counts,
            blocks,
            arrays,
            golden,
            built,
            e_core: must(&dir, "e_core").1,
            e_virt: must(&dir, "e_virt").1,
            norms: must(&dir, "class_norms").1,
            energies: must(&dir, "class_energies").1,
            total: must(&dir, "e_nevpt2_total").1[0],
        }
    }

    /// The state's inputs, its 3-RDMs `three`.
    fn inputs<'a>(&'a self, three: &'a [DeviceBuf<f64>; 3]) -> EnergyInputs<'a> {
        let c = &self.counts;
        let n = c.act;
        let [h1e, h2e, sr, si, sir, dm1, dm2, delta] = &self.arrays;
        let [dm3, f3ca, f3ac] = three;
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
}

/// The eight classes of `inputs` at `batch`, over scratch and a host end
/// of `class_energies_scratch`'s doubles at `batch`.
fn run(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    case: &Case,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
) -> ClassEnergies {
    let (dev, pinned) = class_energies_scratch(&case.counts, batch).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    class_energies(
        gpu,
        &case.counts,
        &case.blocks,
        inputs,
        batch,
        &mut host,
        &mut work,
    )
    .unwrap()
}

/// Slow (#4148): `nevpt2_qd_device.rs`'s
/// `sc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn eight_classes_are_pyscfs_whole_and_in_batches_of_three() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let case = Case::load(&budget, &gpu, name);
        let sources = case
            .golden
            .iter()
            .map(|g| ("golden", g))
            .chain([("rdm3", &case.built)]);
        for (source, three) in sources {
            let inputs = case.inputs(three);
            let all = run(&budget, &gpu, &case, &inputs, Batch::Width(0));
            let in_three = run(&budget, &gpu, &case, &inputs, Batch::Width(3));
            for (k, class) in Class::ALL.iter().enumerate() {
                let (whole, three) = (&all.classes[k], &in_three.classes[k]);
                let (dn, de) = (whole.norm - case.norms[k], whole.energy - case.energies[k]);
                eprintln!(
                    "{name} {source} {class:?}: norm {:.12} ({dn:.1e}), energy {:.12} ({de:.1e})",
                    whole.norm, whole.energy
                );
                assert!(
                    dn.abs() < PYSCF && de.abs() < PYSCF,
                    "{name} {source} {class:?} is {dn:e}, {de:e} off PySCF's"
                );
                let (bn, be) = (three.norm - whole.norm, three.energy - whole.energy);
                assert_eq!(three.amplitudes.len(), whole.amplitudes.len());
                let worst = three
                    .amplitudes
                    .iter()
                    .zip(&whole.amplitudes)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                eprintln!(
                    "{name} {source} {class:?} batched: {bn:.1e}, {be:.1e}, amplitudes {worst:.1e}"
                );
                assert!(
                    bn.abs() < BATCHED && be.abs() < BATCHED,
                    "{name} {source} {class:?} in batches of three is {bn:e}, {be:e} off itself"
                );
                assert!(
                    worst < AMPLITUDES,
                    "{name} {source} {class:?}'s amplitudes in batches of three are {worst:e} off"
                );
            }
            for (what, got) in [("whole", all.total), ("in threes", in_three.total)] {
                let d = got - case.total;
                eprintln!("{name} {source} total {what}: {got:.12} ({d:.1e})");
                assert!(
                    d.abs() < PYSCF,
                    "{name} {source}'s total {what} is {d:e} off"
                );
            }
        }
    }
}

/// A double no run writes: a NaN with a payload.
const SENTINEL: u64 = 0x7ff8_dead_beef_0001;
/// Sentinel doubles past the footprint.
const PAST: usize = 4096;

/// Slow (#4103): `nevpt2_qd_device.rs`' `sc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_footprint_bounds_the_peak_and_the_budget_gives_the_whole_runs_energies() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let case = Case::load(&budget, &gpu, CASES[CASES.len() - 1]);
    let counts = &case.counts;
    let inputs = case.inputs(&case.built);

    // The peak: the last double of the scratch and of the host end a whole
    // run writes, both filled with the sentinel past the footprint.
    let (dev, pinned) = class_energies_scratch(counts, Batch::Width(0)).unwrap();
    let sentinel = f64::from_bits(SENTINEL);
    let mut work = upload(&budget, stream, &vec![sentinel; dev + PAST]);
    let mut end = budget.pinned::<f64>(0, pinned + PAST);
    end.fill(sentinel);
    let mut host = Some(end);
    let all = class_energies(
        &gpu,
        counts,
        &case.blocks,
        &inputs,
        Batch::Width(0),
        &mut host,
        &mut work,
    )
    .unwrap();
    let back = budget.pinned::<f64>(0, dev + PAST);
    let back = stream.download(back, &work).unwrap().sync().unwrap();
    let peak = |v: &[f64]| {
        v.iter()
            .rposition(|x| x.to_bits() != SENTINEL)
            .map_or(0, |k| k + 1)
    };
    let (dev_peak, host_peak) = (peak(&back), peak(&host.unwrap()));
    eprintln!("footprint {dev} and {pinned} doubles, the run's peak {dev_peak} and {host_peak}");
    assert!(
        dev_peak <= dev,
        "the run wrote {dev_peak} doubles of scratch, past {dev}"
    );
    assert!(
        host_peak <= pinned,
        "the run wrote {host_peak} of its host end, past {pinned}"
    );

    // Each class from the budget at the midpoint of its least and its
    // whole-extent footprint.
    let mut below = 0;
    for (k, class) in Class::ALL.into_iter().enumerate() {
        let least = scratch(class, counts, Batch::Budget).unwrap();
        let most = scratch(class, counts, Batch::Width(0)).unwrap();
        if least.0 >= most.0 {
            continue;
        }
        below += 1;
        let room = (least.0.midpoint(most.0), most.1);
        let mut work = budget.device::<f64>(0, room.0);
        let mut host = Some(budget.pinned::<f64>(0, room.1.max(1)));
        let got = class_energy(
            &gpu,
            class,
            counts,
            &case.blocks,
            &inputs,
            Batch::Budget,
            &mut host,
            &mut work,
        )
        .unwrap();
        let whole = &all.classes[k];
        let (dn, de) = (got.norm - whole.norm, got.energy - whole.energy);
        eprintln!(
            "{class:?} from a budget of {} doubles (least {}, whole {}): {dn:.1e}, {de:.1e}",
            room.0, least.0, most.0
        );
        assert!(
            dn.abs() < BATCHED && de.abs() < BATCHED,
            "{class:?} from the budget is {dn:e}, {de:e} off its whole run"
        );
    }
    assert!(below > 0, "no class's least is below its whole footprint");

    // All eight from the budget at their least.
    let least = run(&budget, &gpu, &case, &inputs, Batch::Budget);
    for (k, class) in Class::ALL.into_iter().enumerate() {
        let (got, whole) = (&least.classes[k], &all.classes[k]);
        let (dn, de) = (got.norm - whole.norm, got.energy - whole.energy);
        assert!(
            dn.abs() < BATCHED && de.abs() < BATCHED,
            "{class:?} from the least budget is {dn:e}, {de:e} off its whole run"
        );
    }
    let d = least.total - all.total;
    eprintln!("the eight from the least budget: total {d:.1e} off the whole run's");
    assert!(d.abs() < BATCHED, "the least budget's total is {d:e} off");
}
