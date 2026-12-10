//! `fb_mcscf::nevpt2::qd::sc_effective_hamiltonian` on GPU 0 (tier 4),
//! from each `qd_nevpt2/` case's golden B blocks, active integrals,
//! orbital energies and every ordered pair's transition dm1, dm2, dm3,
//! f3ca and f3ac (`mcscf/gpu/tests/data/README.md`, "`qd_nevpt2/`"):
//!
//! - **Every element against the goldens**: each class's transition norm
//!   against `t_norms`, its coupling against `couplings`, and the
//!   element's total against `heff2`, within 1e-10 hartree, on every case,
//!   the dynamically weighted one among them: the goldens are the same
//!   arithmetic over the same arrays, so they differ by rounding alone
//!   (`docs/nevpt2.md`, "The bars").
//! - **Each diagonal element against `class_energies`** on that state's
//!   own inputs, within 1e-13: it is that arithmetic.
//! - **The diagonal, then each pair's two entries with the kets passed
//!   back**, at batches of three, against the whole n × n call at the whole
//!   extent, within 1e-10 of the pair's largest diagonal class energy:
//!   the walks' sums are reassociated and the division moves.
//! - **A malformed pair set** is an `InvalidConfig` error: not n × n, an
//!   entry not sharing the integrals, a diagonal given in part, an
//!   off-diagonal without its transpose, and kets missing or given beside
//!   the diagonal.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::path::{Path, PathBuf};

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{GpuResources, Part, Stream, part};
use fb_io::npy::read_npy;
use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
use fb_mcscf::nevpt2::qd::sc_effective_hamiltonian;
use fb_mcscf::nevpt2::sc::{
    Batch, Class, ClassEnergies, EnergyInputs, class_energies, class_energies_scratch,
};

/// Every case of `qd_nevpt2/`.
const CASES: [&str; 7] = [
    "h2co_ccpvdz_sa2",
    "h2co_ccpvdz_sa2_weighted",
    "h2co_skew_ccpvdz_sa3",
    "h2co_skew_ccpvdz_sa3_dw",
    "h6_631g_sa2",
    "h8_sto3g_sa3_polished",
    "h8_ring_sto3g_sa3_polished",
];

/// Against the goldens, hartree.
const GOLDEN: f64 = 1e-10;
/// A diagonal element against `class_energies`.
const DIAGONAL: f64 = 1e-13;
/// The diagonal-then-pairs path against the whole call, of the pair's
/// largest diagonal class energy.
const SPLIT: f64 = 1e-10;

fn case(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/qd_nevpt2")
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
/// row-major.
fn must(dir: &Path, name: &str) -> (Vec<usize>, Vec<f64>) {
    let a = read_npy(&dir.join(format!("{name}.npy")))
        .unwrap_or_else(|e| panic!("{dir:?} carries {name}: {e}"));
    // Fortran order is row-major over the reversed extents.
    let reversed: Vec<usize> = a.shape.iter().rev().copied().collect();
    let axes: Vec<usize> = (0..reversed.len()).rev().collect();
    (a.shape, permuted(&a.data, &reversed, &axes))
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

/// The ledger on GPU 0, the libraries checked.
fn card() -> (Ledger, std::sync::Mutex<GpuResources>) {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    (
        Ledger::new(caps, Backing::Real, vec![0], false),
        GpuResources::new(0, 0),
    )
}

/// One case's arrays on GPU 0, and its goldens.
struct Case {
    n: usize,
    counts: Counts,
    blocks: MoBlocks<DeviceBuf<f64>>,
    /// h1e, h2e, h1e_v_Sr, h1e_v_Si, h1e_v_Sir and δ.
    shared: [DeviceBuf<f64>; 6],
    /// Per ordered pair `[I n + J]`: dm1, dm2, dm3, f3ca and f3ac.
    rdms: Vec<[DeviceBuf<f64>; 5]>,
    e_core: Vec<f64>,
    e_virt: Vec<f64>,
    /// `[I, J, k]` row-major.
    t_norms: Vec<f64>,
    couplings: Vec<f64>,
    /// `[I, J]` row-major.
    heff2: Vec<f64>,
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
        let a = counts.act;
        let vc = permuted(&cv, &[counts.core, counts.virt, counts.aux], &[1, 0, 2]);
        let blocks = MoBlocks {
            aa: upload(budget, stream, &aa),
            ca: upload(budget, stream, &ca),
            va: upload(budget, stream, &va),
            cv: upload(budget, stream, &cv),
            vc: upload(budget, stream, &vc),
        };
        let device = |dir: &Path, name: &str| upload(budget, stream, &must(dir, name).1);
        let identity: Vec<f64> = (0..a * a)
            .map(|k| if k / a == k % a { 1.0 } else { 0.0 })
            .collect();
        let shared = [
            device(&dir, "h1e"),
            device(&dir, "h2e"),
            device(&dir, "h1e_v_Sr"),
            device(&dir, "h1e_v_Si"),
            device(&dir, "h1e_v_Sir"),
            upload(budget, stream, &identity),
        ];
        let n = must(&dir, "casci_energies").0[0];
        let rdms = (0..n * n)
            .map(|p| {
                let pair = dir.join(format!("pair_{}_{}", p / n, p % n));
                ["dm1", "dm2", "dm3", "f3ca", "f3ac"].map(|k| device(&pair, k))
            })
            .collect();
        Case {
            n,
            counts,
            blocks,
            shared,
            rdms,
            e_core: must(&dir, "e_core").1,
            e_virt: must(&dir, "e_virt").1,
            t_norms: must(&dir, "t_norms").1,
            couplings: must(&dir, "couplings").1,
            heff2: must(&dir, "heff2").1,
        }
    }

    /// The entry of bra `i` and ket `j`.
    fn inputs(&self, i: usize, j: usize) -> EnergyInputs<'_> {
        let c = &self.counts;
        let a = c.act;
        let [h1e, h2e, sr, si, sir, delta] = &self.shared;
        let [dm1, dm2, dm3, f3ca, f3ac] = &self.rdms[i * self.n + j];
        EnergyInputs {
            h1e: whole(h1e, a * a),
            h2e: whole(h2e, a.pow(4)),
            h1e_v_sr: whole(sr, c.virt * a),
            h1e_v_si: whole(si, a * c.core),
            h1e_v_sir: whole(sir, c.virt * c.core),
            dm1: whole(dm1, a * a),
            dm2: whole(dm2, a.pow(4)),
            dm3: whole(dm3, a.pow(6)),
            f3ca: whole(f3ca, a.pow(6)),
            f3ac: whole(f3ac, a.pow(6)),
            delta: whole(delta, a * a),
            e_core: &self.e_core,
            e_virt: &self.e_virt,
        }
    }

    /// Every entry, or those `keep` keeps.
    fn pairs(&self, keep: impl Fn(usize, usize) -> bool) -> Vec<Option<EnergyInputs<'_>>> {
        (0..self.n * self.n)
            .map(|p| {
                let (i, j) = (p / self.n, p % self.n);
                keep(i, j).then(|| self.inputs(i, j))
            })
            .collect()
    }
}

/// The first `len` elements of `b`.
fn whole(b: &DeviceBuf<f64>, len: usize) -> Part<'_, f64> {
    part(b, 0, len)
}

/// `sc_effective_hamiltonian` of `pairs` at `batch`, over scratch and a
/// host end of `class_energies_scratch`'s doubles.
fn couplings(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    case: &Case,
    pairs: &[Option<EnergyInputs<'_>>],
    kets: &[ClassEnergies],
    batch: Batch,
) -> fb_core::error_handling::Result<Vec<Option<ClassEnergies>>> {
    let (dev, pinned) = class_energies_scratch(&case.counts, batch).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    sc_effective_hamiltonian(
        gpu,
        &case.counts,
        &case.blocks,
        pairs,
        kets,
        batch,
        &mut host,
        &mut work,
    )
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn sc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let case = Case::load(&budget, &gpu, name);
        let n = case.n;
        let all = couplings(
            &budget,
            &gpu,
            &case,
            &case.pairs(|_, _| true),
            &[],
            Batch::Width(0),
        )
        .unwrap();
        let mut worst: f64 = 0.0;
        for i in 0..n {
            for j in 0..n {
                let got = all[i * n + j].as_ref().unwrap();
                for (k, class) in Class::ALL.iter().enumerate() {
                    let at = (i * n + j) * 8 + k;
                    let c = &got.classes[k];
                    let (dn, de) = (c.norm - case.t_norms[at], c.energy - case.couplings[at]);
                    worst = worst.max(dn.abs()).max(de.abs());
                    assert!(
                        dn.abs() < GOLDEN && de.abs() < GOLDEN,
                        "{name} ({i}, {j}) {class:?}: norm {dn:e}, coupling {de:e} off the goldens"
                    );
                }
                let dt = got.total - case.heff2[i * n + j];
                worst = worst.max(dt.abs());
                assert!(
                    dt.abs() < GOLDEN,
                    "{name} ({i}, {j}): total {dt:e} off heff2"
                );
            }
        }
        eprintln!("{name}: every element within {worst:.1e} of the goldens");

        let mut diagonal: f64 = 0.0;
        for j in 0..n {
            let (dev, pinned) = class_energies_scratch(&case.counts, Batch::Width(0)).unwrap();
            let mut work = budget.device::<f64>(0, dev.max(1));
            let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
            let own = class_energies(
                &gpu,
                &case.counts,
                &case.blocks,
                &case.inputs(j, j),
                Batch::Width(0),
                &mut host,
                &mut work,
            )
            .unwrap();
            let got = all[j * n + j].as_ref().unwrap();
            for (k, class) in Class::ALL.iter().enumerate() {
                let (a, b) = (&got.classes[k], &own.classes[k]);
                let d = (a.norm - b.norm).abs().max((a.energy - b.energy).abs());
                diagonal = diagonal.max(d);
                assert!(
                    d < DIAGONAL,
                    "{name} state {j} {class:?} is {d:e} off class_energies"
                );
            }
        }
        eprintln!("{name}: the diagonal within {diagonal:.1e} of class_energies");
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_diagonal_then_each_pair_is_the_whole_call() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let case = Case::load(&budget, &gpu, name);
        let n = case.n;
        let all = couplings(
            &budget,
            &gpu,
            &case,
            &case.pairs(|_, _| true),
            &[],
            Batch::Width(0),
        )
        .unwrap();
        let three = Batch::Width(3);
        let diagonal =
            couplings(&budget, &gpu, &case, &case.pairs(|i, j| i == j), &[], three).unwrap();
        let kets: Vec<ClassEnergies> = (0..n)
            .map(|j| diagonal[j * n + j].clone().unwrap())
            .collect();
        for (i, j) in (0..n).flat_map(|j| (0..j).map(move |i| (i, j))) {
            let keep = |a: usize, b: usize| (a, b) == (i, j) || (a, b) == (j, i);
            let pair = couplings(&budget, &gpu, &case, &case.pairs(keep), &kets, three).unwrap();
            let scale = [i, j]
                .iter()
                .flat_map(|&s| kets[s].classes.iter().map(|c| c.energy.abs()))
                .fold(0.0, f64::max);
            let mut worst: f64 = 0.0;
            for p in 0..n * n {
                let (got, whole) = (&pair[p], &all[p]);
                if !keep(p / n, p % n) {
                    assert!(
                        got.is_none(),
                        "{name}: an omitted entry ({}, {}) came back",
                        p / n,
                        p % n
                    );
                    continue;
                }
                let (got, whole) = (got.as_ref().unwrap(), whole.as_ref().unwrap());
                for (k, class) in Class::ALL.iter().enumerate() {
                    let (a, b) = (&got.classes[k], &whole.classes[k]);
                    let d = (a.norm - b.norm).abs().max((a.energy - b.energy).abs());
                    worst = worst.max(d);
                    assert!(
                        d < SPLIT * scale,
                        "{name} ({}, {}) {class:?} split is {d:e} off the whole call, past {:e}",
                        p / n,
                        p % n,
                        SPLIT * scale
                    );
                }
            }
            for j in 0..n {
                let (a, b) = (&diagonal[j * n + j], &all[j * n + j]);
                let d = (a.as_ref().unwrap().total - b.as_ref().unwrap().total).abs();
                worst = worst.max(d);
                assert!(
                    d < SPLIT * scale,
                    "{name} state {j}'s diagonal is {d:e} off"
                );
            }
            eprintln!(
                "{name} pair ({i}, {j}): the split within {worst:.1e} of the whole call (bar {:.1e})",
                SPLIT * scale
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_malformed_pair_set_is_an_invalid_config_error() {
    let (ledger, gpu) = card();
    let budget = ledger.budget("test");
    let gpu = gpu.lock().unwrap();
    let case = Case::load(&budget, &gpu, "h6_631g_sa2");
    let refused = |pairs: &[Option<EnergyInputs<'_>>], kets: &[ClassEnergies], what: &str| {
        let e = couplings(&budget, &gpu, &case, pairs, kets, Batch::Width(0))
            .err()
            .unwrap_or_else(|| panic!("{what} was taken"));
        eprintln!("{what}: {e}");
        assert_eq!(e.kind, ErrorKind::InvalidConfig, "{what}: {e}");
    };
    let every = case.pairs(|_, _| true);
    refused(&every[..3], &[], "three entries");
    refused(&[], &[], "no entry");
    refused(&[None, None, None, None], &[], "every entry omitted");

    // An entry whose orbital energies are a copy, not the shared ones.
    let e_core = case.e_core.clone();
    let mut copied = every.clone();
    copied[1] = copied[1].map(|p| EnergyInputs {
        e_core: &e_core,
        ..p
    });
    refused(&copied, &[], "an entry not sharing the orbital energies");
    let mut other = every.clone();
    other[2] = other[2].map(|p| EnergyInputs { h1e: p.dm1, ..p });
    refused(&other, &[], "an entry not sharing h1e");

    refused(
        &case.pairs(|i, j| (i, j) != (1, 1)),
        &[],
        "a diagonal given in part",
    );
    refused(
        &case.pairs(|i, j| (i, j) != (1, 0)),
        &[],
        "(0, 1) without its transpose",
    );

    let diagonal = couplings(
        &budget,
        &gpu,
        &case,
        &case.pairs(|i, j| i == j),
        &[],
        Batch::Width(0),
    )
    .unwrap();
    let kets: Vec<ClassEnergies> = [0, 3].map(|k| diagonal[k].clone().unwrap()).to_vec();
    let pair = case.pairs(|i, j| i != j);
    refused(&pair, &kets[..1], "the diagonal omitted with one ket");
    refused(&every, &kets, "kets beside the diagonal");
    let mut short = kets.clone();
    short[1].classes[0].amplitudes.pop();
    refused(&pair, &short, "a ket short of its class's perturbers");
}
