//! `fb_mcscf::nevpt2::pc_adjoint`'s reverse of Sijrs, Sijr, Srsi, Srs and
//! Sij on GPU 0 (tier 4), from `nevpt2/`'s golden inputs
//! (`mcscf/gpu/tests/data/README.md`, "`nevpt2/`") on N₂ cc-pVDZ CAS(4,4),
//! from the CASCI's orbitals and from the CASSCF's, the two cases whose
//! metrics keep their rank over the stencil:
//!
//! - **Each class's bars against the five-point difference of its
//!   energy** along two random directions, each moving every field of
//!   `EnergyInputs` but δ and every element of B in the MO basis by a unit
//!   vector of its own: ⟨bars, direction⟩ + ⟨Λ, direction of B⟩ against
//!   the committed difference (`tests/data/nevpt2_pc_adjoint_device_fd.json`,
//!   the generator below) within 1e-7 of the largest of its terms, the
//!   difference's truncation `h⁴ E⁽⁵⁾ / 30` and its rounding `~ ε |E| / h`.
//!   PC's E⁽⁵⁾ goes as its metric's smallest kept eigenvalue to the −5th:
//!   Srs's and Sij's keep modes at 6.7e-5 (CASCI) and 1.2e-4 (CASSCF) of
//!   their largest, and at SC's step, 2.5e-4, a random RDM direction pushes
//!   them through the cut. So the step is 5e-6. Measured on CAS(4,4)'s
//!   Sij, the worst, the truncation fell as h⁴, 4.4e-7 at h = 5e-5 to
//!   1.0e-10 at 6.25e-6, a missing term would not; at 5e-6 every check is
//!   at most 4.4e-11, the rounding floor about 2e-11, against bars of 7e-11
//!   to 4e-10. Neither case's metrics drop a mode at any point of the
//!   stencil (the generator asserts the count constant over it), so the
//!   solve's fixed-eigenbasis derivative is exact there. The class energy
//!   and its dropped count at the undisplaced inputs are the guard, within
//!   1e-12 of the stored ones.
//! - **Each class in batches of three against itself whole**: every bar
//!   within 1e-13 of the largest bar, the same sums reassociated by a
//!   gemm's blocking alone; and the returned energy against
//!   `class_energy`'s within 1e-13, its amplitudes within 1e-10 (the
//!   forward's batched bars, `nevpt2_pc_device.rs`).
//! - **PC's invariance**: with the orbital energies of the first two core
//!   orbitals forced equal, and of the first two virtuals, every class is
//!   invariant to their rotation, so A's entry for each pair, ⟨Λ, ∂B⟩ along
//!   `C exp(κ)` (`docs/nevpt2_gradient.md`, "The reverse pass and the
//!   orbital source term"), is round-off: within 1e-12 of A's largest
//!   entry over the core–core and virtual–virtual pairs, on CAS(4,4).

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use common::fd;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{GpuResources, Stream, part, part_mut, syevd_lwork};
use fb_io::npy::read_npy;
use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
use fb_mcscf::nevpt2::pc::{ClassEnergy, class_energy, scratch};
use fb_mcscf::nevpt2::pc_adjoint::{adjoint_scratch, class_energy_adjoint};
use fb_mcscf::nevpt2::sc::{Batch, Class, EnergyInputs};
use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;

const TEST: &str = "nevpt2_pc_adjoint_device";
/// The step, the data's seed (none) and the directions' the reference was
/// taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: 5e-6,
    seed: 0,
    directions: [33_191, 33_192],
};
/// ⟨bars, direction⟩ against the difference, relative to the largest term.
const DIFFERENCE: f64 = 1e-7;
/// The class energy and dropped count at the undisplaced inputs against
/// the stored ones.
const GUARD: f64 = 1e-12;
/// In batches against whole: the bars, relative to the largest; the
/// energy; the amplitudes.
const BATCHED: f64 = 1e-13;
const AMPLITUDES: f64 = 1e-10;
/// An inactive pair's A at equal orbital energies, relative to A's
/// largest entry.
const INVARIANT: f64 = 1e-12;
/// The cut's floor: the round-off cut alone.
const FLOOR: f64 = 0.0;

/// The classes built here.
const CLASSES: [Class; 5] = [
    Class::Sijrs,
    Class::Sijr,
    Class::Srsi,
    Class::Srs,
    Class::Sij,
];

/// The cases: their keys and golden directories.
const CASES: [(&str, &str); 2] = [
    ("cas44", "n2_ccpvdz_cas44_df"),
    ("cas44_casscf", "n2_ccpvdz_cas44_casscf_df"),
];

fn case_dir(name: &str) -> PathBuf {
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
/// elements row-major.
fn must(dir: &Path, name: &str) -> (Vec<usize>, Vec<f64>) {
    let a = read_npy(&dir.join(format!("{name}.npy"))).unwrap();
    // Fortran order is row-major over the reversed extents.
    let reversed: Vec<usize> = a.shape.iter().rev().copied().collect();
    let axes: Vec<usize> = (0..reversed.len()).rev().collect();
    (a.shape, permuted(&a.data, &reversed, &axes))
}

fn upload(budget: &Budget<'_>, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let len = values.len().max(1);
    let mut buf = budget.device::<f64>(0, len);
    let mut staged = budget.pinned::<f64>(0, len);
    staged[..values.len()].copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

fn download(budget: &Budget<'_>, stream: &Stream, buf: &DeviceBuf<f64>, len: usize) -> Vec<f64> {
    let host = budget.pinned::<f64>(0, len.max(1));
    let host = stream
        .download(host, &part(buf, 0, len))
        .unwrap()
        .sync()
        .unwrap();
    host[..len].to_vec()
}

fn ledger() -> Ledger {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Ledger::new(caps, Backing::Real, vec![0], false)
}

/// The fields of `EnergyInputs` on the host, in this order: h1e, h2e,
/// h1e_v_Sr, h1e_v_Si, h1e_v_Sir, dm1, dm2, dm3, f3ca, f3ac, e_core,
/// e_virt; and B over every orbital, `[p][q][Q]`, core, active, virtual.
const FIELDS: [&str; 12] = [
    "h1e",
    "h2e",
    "h1e_v_Sr",
    "h1e_v_Si",
    "h1e_v_Sir",
    "dm1",
    "dm2",
    "dm3",
    "f3ca",
    "f3ac",
    "e_core",
    "e_virt",
];

#[derive(Clone)]
struct Point {
    fields: Vec<Vec<f64>>,
    b: Vec<f64>,
}

impl Point {
    /// `self + t d`.
    fn moved(&self, d: &Point, t: f64) -> Point {
        let add = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x + t * y).collect();
        Point {
            fields: self
                .fields
                .iter()
                .zip(&d.fields)
                .map(|(a, b)| add(a, b))
                .collect(),
            b: add(&self.b, &d.b),
        }
    }
}

/// A case's undisplaced point and counts: B symmetric in its pair, every
/// block the golden ones and their transposes, the rest (no class reads
/// it) zero.
fn load(case: &str) -> (Counts, Point) {
    let dir = case_dir(case);
    let (aa_shape, _) = must(&dir, "B_aa");
    let (cv_shape, _) = must(&dir, "B_cv");
    let counts = Counts {
        aux: aa_shape[0],
        core: cv_shape[1],
        act: aa_shape[1],
        virt: cv_shape[2],
    };
    let fields: Vec<Vec<f64>> = FIELDS.iter().map(|f| must(&dir, f).1).collect();
    let (nc, n, q) = (counts.core, counts.act, counts.aux);
    let n_mo = nc + n + counts.virt;
    let mut b = vec![0.0; n_mo * n_mo * q];
    for (name, x0, y0) in [
        ("B_aa", nc, nc),
        ("B_ca", 0, nc),
        ("B_va", nc + n, nc),
        ("B_cv", 0, nc + n),
    ] {
        let (shape, data) = must(&dir, name);
        let (nx, ny) = (shape[1], shape[2]);
        for l in 0..q {
            for x in 0..nx {
                for y in 0..ny {
                    let v = data[(l * nx + x) * ny + y];
                    b[((x0 + x) * n_mo + y0 + y) * q + l] = v;
                    b[((y0 + y) * n_mo + x0 + x) * q + l] = v;
                }
            }
        }
    }
    (counts, Point { fields, b })
}

/// The direction of `seed`: each field and B a unit vector of its own.
fn direction(seed: u64, at: &Point) -> Point {
    Point {
        fields: at
            .fields
            .iter()
            .enumerate()
            .map(|(k, f)| fd::direction(seed * 100 + k as u64, f.len()))
            .collect(),
        b: fd::direction(seed * 100 + 99, at.b.len()),
    }
}

/// `full`'s corner `[x0, x0 + nx) × [y0, y0 + ny)`, `[x][y][Q]`, or its
/// swap `[y][x][Q]`.
fn corner(
    full: &[f64],
    c: &Counts,
    (x0, nx): (usize, usize),
    (y0, ny): (usize, usize),
    swap: bool,
) -> Vec<f64> {
    let n_mo = c.core + c.act + c.virt;
    let q = c.aux;
    let mut out = Vec::with_capacity(nx * ny * q);
    let (outer, inner) = if swap { (ny, nx) } else { (nx, ny) };
    for a in 0..outer {
        for b in 0..inner {
            let (x, y) = if swap { (b, a) } else { (a, b) };
            let at = ((x0 + x) * n_mo + y0 + y) * q;
            out.extend_from_slice(&full[at..at + q]);
        }
    }
    out
}

/// A point on GPU 0.
struct OnCard {
    blocks: MoBlocks<DeviceBuf<f64>>,
    /// The fields but the orbital energies, then δ.
    arrays: Vec<DeviceBuf<f64>>,
    e_core: Vec<f64>,
    e_virt: Vec<f64>,
}

impl OnCard {
    fn new(budget: &Budget<'_>, stream: &Stream, c: &Counts, p: &Point) -> OnCard {
        let (nc, n, nv) = (c.core, c.act, c.virt);
        let up = |v: &[f64]| upload(budget, stream, v);
        let blocks = MoBlocks {
            aa: up(&corner(&p.b, c, (nc, n), (nc, n), false)),
            ca: up(&corner(&p.b, c, (0, nc), (nc, n), false)),
            va: up(&corner(&p.b, c, (nc + n, nv), (nc, n), false)),
            cv: up(&corner(&p.b, c, (0, nc), (nc + n, nv), false)),
            vc: up(&corner(&p.b, c, (0, nc), (nc + n, nv), true)),
        };
        let identity: Vec<f64> = (0..n * n)
            .map(|k| if k / n == k % n { 1.0 } else { 0.0 })
            .collect();
        let mut arrays: Vec<DeviceBuf<f64>> = p.fields[..10].iter().map(|f| up(f)).collect();
        arrays.push(up(&identity));
        OnCard {
            blocks,
            arrays,
            e_core: p.fields[10].clone(),
            e_virt: p.fields[11].clone(),
        }
    }

    fn inputs(&self, p: &Point) -> EnergyInputs<'_> {
        let a = &self.arrays;
        let w = |k: usize| part(&a[k], 0, p.fields[k].len());
        EnergyInputs {
            h1e: w(0),
            h2e: w(1),
            h1e_v_sr: w(2),
            h1e_v_si: w(3),
            h1e_v_sir: w(4),
            dm1: w(5),
            dm2: w(6),
            dm3: w(7),
            f3ca: w(8),
            f3ac: w(9),
            delta: part(&a[10], 0, p.fields[5].len()),
            e_core: &self.e_core,
            e_virt: &self.e_virt,
        }
    }
}

/// syevd's work at every order up to these classes' largest basis,
/// `n_act²`.
fn lwork(gpu: &GpuResources, c: &Counts) -> usize {
    syevd_lwork(1..=c.act.pow(2), |k| gpu.syevd_lwork(k)).unwrap()
}

/// `class_energy` at `p`, whole.
fn energy(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    class: Class,
    p: &Point,
) -> ClassEnergy {
    let card = OnCard::new(budget, gpu.stream(), c, p);
    let (dev, pinned) = scratch(class, c, Batch::Width(0), lwork(gpu, c)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    class_energy(
        gpu,
        class,
        c,
        &card.blocks,
        &card.inputs(p),
        Batch::Width(0),
        FLOOR,
        &mut host,
        &mut host_info,
        &mut work,
        &mut info,
    )
    .unwrap()
}

/// The reverse at `p` at `batch`: the forward's answer, and the bars,
/// each field's in `FIELDS`' order, then Λ.
fn adjoint(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    class: Class,
    p: &Point,
    batch: Batch,
) -> (ClassEnergy, Vec<Vec<f64>>) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let lens: Vec<usize> = p.fields[..10].iter().map(Vec::len).collect();
    let mut bufs: Vec<DeviceBuf<f64>> = lens
        .iter()
        .map(|&l| upload(budget, stream, &vec![0.0; l]))
        .collect();
    let mut lambda = upload(budget, stream, &vec![0.0; p.b.len()]);
    let mut e_core = vec![0.0; c.core];
    let mut e_virt = vec![0.0; c.virt];
    let (dev, pinned) = adjoint_scratch(class, c, batch, lwork(gpu, c)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let got = {
        let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] = &mut bufs[..] else {
            unreachable!()
        };
        let mut bars = EnergyBars {
            h1e: part_mut(h1e, 0, lens[0]),
            h2e: part_mut(h2e, 0, lens[1]),
            h1e_v_sr: part_mut(sr, 0, lens[2]),
            h1e_v_si: part_mut(si, 0, lens[3]),
            h1e_v_sir: part_mut(sir, 0, lens[4]),
            dm1: part_mut(dm1, 0, lens[5]),
            dm2: part_mut(dm2, 0, lens[6]),
            dm3: part_mut(dm3, 0, lens[7]),
            f3ca: part_mut(f3ca, 0, lens[8]),
            f3ac: part_mut(f3ac, 0, lens[9]),
            e_core: &mut e_core,
            e_virt: &mut e_virt,
        };
        let len = p.b.len();
        class_energy_adjoint(
            gpu,
            class,
            c,
            &card.blocks,
            &card.inputs(p),
            batch,
            FLOOR,
            &mut bars,
            (&mut part_mut(&mut lambda, 0, len), 0),
            &mut host,
            &mut host_info,
            &mut work,
            &mut info,
        )
        .unwrap()
    };
    let mut out: Vec<Vec<f64>> = bufs
        .iter()
        .zip(&lens)
        .map(|(b, &l)| download(budget, stream, b, l))
        .collect();
    out.push(e_core);
    out.push(e_virt);
    out.push(download(budget, stream, &lambda, p.b.len()));
    (got, out)
}

/// The products ⟨bar, direction⟩, field by field, then B's.
fn terms(bars: &[Vec<f64>], d: &Point) -> Vec<f64> {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut out: Vec<f64> = bars[..12]
        .iter()
        .zip(&d.fields)
        .map(|(a, b)| dot(a, b))
        .collect();
    out.push(dot(&bars[12], &d.b));
    out
}

fn key(case: &str, class: Class) -> String {
    format!("{case}/{class:?}")
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_classs_bars_match_the_difference_of_its_energy() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let mut seen = 0;
    for (name, case) in CASES {
        let (c, at) = load(case);
        for class in CLASSES {
            let reference = fd::read(TEST, &TAKEN, &key(name, class));
            let (got, bars) = adjoint(&budget, &gpu, &c, class, &at, Batch::Width(0));
            fd::guard(TEST, &reference, &[got.energy, got.dropped as f64], GUARD);
            for (u, &seed) in TAKEN.directions.iter().enumerate() {
                let t = terms(&bars, &direction(seed, &at));
                let sum: f64 = t.iter().sum();
                let largest = t.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                let diff = reference.difference[u][0];
                let off = (sum - diff).abs();
                eprintln!(
                    "{name} {class:?} direction {u}: ⟨bars, d⟩ {sum:.12e}, difference {diff:.12e}, \
                     off {off:.1e} of the largest term {largest:.1e}"
                );
                assert!(
                    off <= DIFFERENCE * largest,
                    "{name} {class:?} along direction {u} is {off:e} off the difference, past \
                     {DIFFERENCE:e} of {largest:e}"
                );
                seen += 1;
            }
        }
    }
    assert_eq!(seen, 2 * CASES.len() * CLASSES.len());
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_class_in_batches_of_three_is_itself_whole() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (name, case) in CASES {
        let (c, at) = load(case);
        for class in CLASSES {
            let forward = energy(&budget, &gpu, &c, class, &at);
            let (whole, wb) = adjoint(&budget, &gpu, &c, class, &at, Batch::Width(0));
            let (three, tb) = adjoint(&budget, &gpu, &c, class, &at, Batch::Width(3));
            for got in [&whole, &three] {
                let de = got.energy - forward.energy;
                assert!(
                    de.abs() < BATCHED && got.dropped == forward.dropped,
                    "{name} {class:?}'s reverse gives {de:e} off the forward's, dropping {} of \
                     its {}",
                    got.dropped,
                    forward.dropped
                );
                assert_eq!(got.g.len(), forward.g.len());
                let worst = got
                    .g
                    .iter()
                    .zip(&forward.g)
                    .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
                assert!(
                    worst < AMPLITUDES,
                    "{name} {class:?}'s amplitudes {worst:e} off"
                );
            }
            let largest = wb.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));
            let worst = wb
                .iter()
                .flatten()
                .zip(tb.iter().flatten())
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
            eprintln!(
                "{name} {class:?} in threes: bars {worst:.1e} off whole, of the largest {largest:.1e}"
            );
            assert!(largest > 0.0, "{name} {class:?} has no bar");
            assert!(
                worst <= BATCHED * largest,
                "{name} {class:?}'s bars in batches of three are {worst:e} off whole"
            );
        }
    }
}

/// A over every orbital pair, `n_mo × n_mo` row-major: `A = X − Xᵀ` with
/// `X_xy = Σ_{q,L} (B_xqL Λ_yqL + B_qxL Λ_qyL)`, ⟨Λ, ∂B⟩ along the
/// rotation of x into y, B symmetric in its pair.
fn orbital_gradient(b: &[f64], lambda: &[f64], n_mo: usize, aux: usize) -> Vec<f64> {
    let mut x = vec![0.0; n_mo * n_mo];
    for p in 0..n_mo {
        for r in 0..n_mo {
            let mut sum = 0.0;
            for q in 0..n_mo {
                for l in 0..aux {
                    sum += b[(p * n_mo + q) * aux + l] * lambda[(r * n_mo + q) * aux + l]
                        + b[(q * n_mo + p) * aux + l] * lambda[(q * n_mo + r) * aux + l];
                }
            }
            x[p * n_mo + r] = sum;
        }
    }
    (0..n_mo * n_mo)
        .map(|k| x[k] - x[(k % n_mo) * n_mo + k / n_mo])
        .collect()
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_inactive_pair_at_equal_orbital_energies_takes_no_rotation() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, mut at) = load(CASES[0].1);
    let (nc, n, nv) = (c.core, c.act, c.virt);
    assert!(nc >= 2 && nv >= 2, "the case has two core and two virtuals");
    for field in [10, 11] {
        let e = &mut at.fields[field];
        let mean = 0.5 * (e[0] + e[1]);
        e[0] = mean;
        e[1] = mean;
    }
    let n_mo = nc + n + nv;
    let (core, virt) = ((0, 1), (nc + n, nc + n + 1));
    for class in CLASSES {
        let (_, bars) = adjoint(&budget, &gpu, &c, class, &at, Batch::Width(0));
        let a = orbital_gradient(&at.b, &bars[12], n_mo, c.aux);
        let inactive = |p: usize, q: usize| (p < nc && q < nc) || (p >= nc + n && q >= nc + n);
        let largest = (0..n_mo * n_mo)
            .filter(|&k| inactive(k / n_mo, k % n_mo))
            .fold(0.0_f64, |m, k| m.max(a[k].abs()));
        assert!(largest > 0.0, "{class:?} has no inactive A");
        for (p, q) in [core, virt] {
            let entry = a[p * n_mo + q];
            eprintln!("{class:?}: A[{p}, {q}] {entry:.1e} of A's largest {largest:.1e}");
            assert!(
                entry.abs() <= INVARIANT * largest,
                "{class:?}'s A[{p}, {q}] at equal orbital energies is {entry:e}, past \
                 {INVARIANT:e} of {largest:e}"
            );
        }
    }
}

/// The five-point differences of each case's class energies along
/// `TAKEN`'s directions, and each energy and its dropped count, its guard
/// (`docs/testing.md`, "Finite-difference references are generated, not
/// recomputed"). Every point of the stencil drops no mode.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let h = TAKEN.h;
    let mut cases = BTreeMap::new();
    for (name, case) in CASES {
        let (c, at) = load(case);
        for class in CLASSES {
            let undisplaced = energy(&budget, &gpu, &c, class, &at);
            let e = |p: &Point| {
                let got = energy(&budget, &gpu, &c, class, p);
                assert_eq!(
                    got.dropped, undisplaced.dropped,
                    "{name} {class:?}'s kept rank moves along the stencil"
                );
                got.energy
            };
            let difference = TAKEN
                .directions
                .iter()
                .map(|&seed| {
                    let d = direction(seed, &at);
                    let f: Vec<f64> = [-2.0, -1.0, 1.0, 2.0]
                        .iter()
                        .map(|t| e(&at.moved(&d, t * h)))
                        .collect();
                    vec![(f[0] - 8.0 * f[1] + 8.0 * f[2] - f[3]) / (12.0 * h)]
                })
                .collect();
            eprintln!(
                "{name} {class:?}: dropped {}, cut {:.1e}, kept {:.1e}",
                undisplaced.dropped, undisplaced.cut, undisplaced.kept
            );
            cases.insert(
                key(name, class),
                fd::Case {
                    value: vec![undisplaced.energy, undisplaced.dropped as f64],
                    difference,
                },
            );
        }
    }
    fd::write(TEST, &TAKEN, &cases);
}
