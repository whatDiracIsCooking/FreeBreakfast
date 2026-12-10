//! `fb_mcscf::nevpt2::sc_adjoint`'s reverse of Sijrs, Sijr, Srsi, Srs and
//! Sij on GPU 0 (tier 4), from `nevpt2/`'s golden inputs
//! (`mcscf/gpu/tests/data/README.md`, "`nevpt2/`") on N₂ cc-pVDZ CAS(4,4)
//! and CAS(8,8), the cases that carry their 3-RDMs:
//!
//! - **Each class's bars against the five-point difference of its
//!   energy** along two random directions, each moving every field of
//!   `EnergyInputs` but δ and every element of B in the MO basis (the
//!   blocks the slabs read, B_vc as B_cv's corner): ⟨bars, direction⟩ +
//!   ⟨Λ, direction of B⟩ against the committed difference
//!   (`tests/data/nevpt2_sc_adjoint_device_fd.json`, the generator below)
//!   within 1e-7 of the largest of its terms, the field-by-field products:
//!   the difference's truncation `h⁴ E⁽⁵⁾ / 30` and its rounding `~ ε |E| /
//!   h`. Along a direction of unit norm on each field the truncation is
//!   largest on CAS(4,4)'s Sij, whose small-norm perturbers make `E⁽⁵⁾`
//!   large: measured 1.6e-9 at h = 1e-3, falling as h⁴, so the step is
//!   2.5e-4, where it is about 6e-12 and the rounding about 1e-13, both
//!   far under the bar. CAS(4,4) is run twice more with dm1
//!   scaled to two active electrons (Srs) and to two active holes (Sij),
//!   so each one-function class's η is differentiated; an adjoint check
//!   does not need the scaled state to be physical. The class energy at
//!   the undisplaced inputs is the guard, within 1e-12 of the stored one.
//! - **Each class in batches of three against itself whole**: every bar
//!   within 1e-13 of the largest bar, the same sums reassociated by a
//!   gemm's blocking alone; and the returned norm and energy against
//!   `class_energy`'s within 1e-13, its amplitudes within 1e-10 (the
//!   forward's batched bars, `nevpt2_sc_device.rs`).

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
use fb_core_gpu::device::{GpuResources, Stream, part, part_mut};
use fb_io::npy::read_npy;
use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
use fb_mcscf::nevpt2::sc::{Batch, Class, ClassEnergy, EnergyInputs, class_energy, scratch};
use fb_mcscf::nevpt2::sc_adjoint::{EnergyBars, adjoint_scratch, class_energy_adjoint};

const TEST: &str = "nevpt2_sc_adjoint_device";
/// The step, the data's seed (none) and the directions' the reference was
/// taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: 2.5e-4,
    seed: 0,
    directions: [33_141, 33_142],
};
/// ⟨bars, direction⟩ against the difference, relative to the largest term.
const DIFFERENCE: f64 = 1e-7;
/// The class energy at the undisplaced inputs against the stored one.
const GUARD: f64 = 1e-12;
/// In batches against whole: the bars, relative to the largest; the norm
/// and energy; the amplitudes.
const BATCHED: f64 = 1e-13;
const AMPLITUDES: f64 = 1e-10;

/// The classes built here.
const CLASSES: [Class; 5] = [
    Class::Sijrs,
    Class::Sijr,
    Class::Srsi,
    Class::Srs,
    Class::Sij,
];

/// A variant: its key, its golden case, dm1's scale, and its classes.
struct Variant {
    key: &'static str,
    case: &'static str,
    dm1: f64,
    classes: &'static [Class],
}

const VARIANTS: [Variant; 4] = [
    Variant {
        key: "cas44",
        case: "n2_ccpvdz_cas44_df",
        dm1: 1.0,
        classes: &CLASSES,
    },
    Variant {
        key: "cas88",
        case: "n2_ccpvdz_cas88_df",
        dm1: 1.0,
        classes: &CLASSES,
    },
    // dm1's trace 2: Srs is a one-function class.
    Variant {
        key: "cas44_two_electrons",
        case: "n2_ccpvdz_cas44_df",
        dm1: 0.5,
        classes: &[Class::Srs],
    },
    // dm1's trace 6 of 8: Sij is.
    Variant {
        key: "cas44_two_holes",
        case: "n2_ccpvdz_cas44_df",
        dm1: 1.5,
        classes: &[Class::Sij],
    },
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

/// A variant's undisplaced point and counts.
fn load(v: &Variant) -> (Counts, Point) {
    let dir = case_dir(v.case);
    let (aa_shape, _) = must(&dir, "B_aa");
    let (cv_shape, _) = must(&dir, "B_cv");
    let counts = Counts {
        aux: aa_shape[0],
        core: cv_shape[1],
        act: aa_shape[1],
        virt: cv_shape[2],
    };
    let mut fields: Vec<Vec<f64>> = FIELDS.iter().map(|f| must(&dir, f).1).collect();
    for x in &mut fields[5] {
        *x *= v.dm1;
    }
    // B over every orbital: the golden blocks at their corners, the rest
    // (no class reads it) zero.
    let (nc, n, nv, q) = (counts.core, counts.act, counts.virt, counts.aux);
    let n_mo = nc + n + nv;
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
                    b[((x0 + x) * n_mo + y0 + y) * q + l] = data[(l * nx + x) * ny + y];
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

/// `class_energy` at `p`, whole.
fn energy(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    class: Class,
    p: &Point,
) -> ClassEnergy {
    let card = OnCard::new(budget, gpu.stream(), c, p);
    let (dev, pinned) = scratch(class, c, Batch::Width(0)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    class_energy(
        gpu,
        class,
        c,
        &card.blocks,
        &card.inputs(p),
        Batch::Width(0),
        &mut host,
        &mut work,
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
    let (dev, pinned) = adjoint_scratch(class, c, batch).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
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
            &mut bars,
            (&mut part_mut(&mut lambda, 0, len), 0),
            &mut host,
            &mut work,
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

fn key(v: &Variant, class: Class) -> String {
    format!("{}/{class:?}", v.key)
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_classs_bars_match_the_difference_of_its_energy() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let mut seen = 0;
    for v in &VARIANTS {
        let (c, at) = load(v);
        for &class in v.classes {
            let reference = fd::read(TEST, &TAKEN, &key(v, class));
            let (got, bars) = adjoint(&budget, &gpu, &c, class, &at, Batch::Width(0));
            fd::guard(TEST, &reference, &[got.energy], GUARD);
            for (u, &seed) in TAKEN.directions.iter().enumerate() {
                let t = terms(&bars, &direction(seed, &at));
                let sum: f64 = t.iter().sum();
                let largest = t.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                let diff = reference.difference[u][0];
                let off = (sum - diff).abs();
                eprintln!(
                    "{} {class:?} direction {u}: ⟨bars, d⟩ {sum:.12e}, difference {diff:.12e}, \
                     off {off:.1e} of the largest term {largest:.1e}",
                    v.key
                );
                assert!(
                    off <= DIFFERENCE * largest,
                    "{} {class:?} along direction {u} is {off:e} off the difference, past \
                     {DIFFERENCE:e} of {largest:e}",
                    v.key
                );
                seen += 1;
            }
        }
    }
    assert_eq!(seen, 2 * (2 * CLASSES.len() + 2));
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_class_in_batches_of_three_is_itself_whole() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for v in &VARIANTS[..2] {
        let (c, at) = load(v);
        for &class in v.classes {
            let forward = energy(&budget, &gpu, &c, class, &at);
            let (whole, wb) = adjoint(&budget, &gpu, &c, class, &at, Batch::Width(0));
            let (three, tb) = adjoint(&budget, &gpu, &c, class, &at, Batch::Width(3));
            for got in [&whole, &three] {
                let (dn, de) = (got.norm - forward.norm, got.energy - forward.energy);
                assert!(
                    dn.abs() < BATCHED && de.abs() < BATCHED,
                    "{} {class:?}'s reverse gives {dn:e}, {de:e} off the forward's",
                    v.key
                );
                let worst = got
                    .amplitudes
                    .iter()
                    .zip(&forward.amplitudes)
                    .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
                assert_eq!(got.amplitudes.len(), forward.amplitudes.len());
                assert!(
                    worst < AMPLITUDES,
                    "{} {class:?}'s amplitudes {worst:e} off",
                    v.key
                );
            }
            let largest = wb.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));
            let worst = wb
                .iter()
                .flatten()
                .zip(tb.iter().flatten())
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
            eprintln!(
                "{} {class:?} in threes: bars {worst:.1e} off whole, of the largest {largest:.1e}",
                v.key
            );
            assert!(largest > 0.0, "{} {class:?} has no bar", v.key);
            assert!(
                worst <= BATCHED * largest,
                "{} {class:?}'s bars in batches of three are {worst:e} off whole",
                v.key
            );
        }
    }
}

/// The five-point differences of each variant's class energies along
/// `TAKEN`'s directions, and each energy, its guard (`docs/testing.md`,
/// "Finite-difference references are generated, not recomputed").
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
    for v in &VARIANTS {
        let (c, at) = load(v);
        for &class in v.classes {
            let e = |p: &Point| energy(&budget, &gpu, &c, class, p).energy;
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
            cases.insert(
                key(v, class),
                fd::Case {
                    value: vec![e(&at)],
                    difference,
                },
            );
        }
    }
    fd::write(TEST, &TAKEN, &cases);
}
