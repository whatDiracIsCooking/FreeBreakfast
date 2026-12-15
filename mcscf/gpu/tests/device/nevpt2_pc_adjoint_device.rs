//! `fb_mcscf::nevpt2::pc_adjoint`'s reverse on GPU 0 (tier 4), from
//! `nevpt2/`'s golden inputs (`mcscf/gpu/tests/data/README.md`,
//! "`nevpt2/`") on N₂ cc-pVDZ:
//!
//! - **Each of Sijrs, Sijr, Srsi, Srs and Sij against the five-point
//!   difference of its energy** on CAS(4,4) from the CASCI's orbitals and
//!   from the CASSCF's, along two random directions, each moving every
//!   field of `EnergyInputs` but δ and every element of B in the MO basis
//!   by a unit vector of its own: ⟨bars, direction⟩ + ⟨Λ, direction of B⟩
//!   against the committed difference
//!   (`tests/data/nevpt2_pc_adjoint_device_fd.json`, the generator below)
//!   within 1e-7 of the largest of its terms, the difference's truncation
//!   `h⁴ E⁽⁵⁾ / 30` and its rounding `~ ε |E| / h`. PC's E⁽⁵⁾ goes as its
//!   metric's smallest kept eigenvalue to the −5th: Srs's and Sij's keep
//!   modes at 6.7e-5 (CASCI) and 1.2e-4 (CASSCF) of their largest, and at
//!   SC's step, 2.5e-4, a random RDM direction pushes them through the cut.
//!   So the step is 5e-6. Measured on CAS(4,4)'s Sij, the worst, the
//!   truncation fell as h⁴, 4.4e-7 at h = 5e-5 to 1.0e-10 at 6.25e-6, a
//!   missing term would not; at 5e-6 every check is at most 4.4e-11, the
//!   rounding floor about 2e-11, against bars of 7e-11 to 4e-10. These
//!   five drop no mode at any point of the stencil (the generator asserts
//!   the count constant over it). The class energy and its dropped count
//!   at the undisplaced inputs are the guard, within 1e-12 of the stored
//!   ones.
//! - **The whole call against the five-point difference of the PC
//!   correlation energy** at the same step, on three cases: CAS(4,4) from
//!   the CASCI's orbitals, CAS(4,4) from the CASSCF's with its lowest core
//!   orbital frozen (Λ over every orbital, the frozen one before the
//!   correlated frame, its column out of `h1e_v_si`, `h1e_v_sir` and the
//!   core energies), and CAS(8,8) at a conditioning floor of 3.5e-3, which
//!   drops real modes of every class but Sijrs, where the kept span's
//!   rotation is the derivative's (measured with the rotation left out:
//!   6.2e-5 off the difference, against 3.7e-11 with it). CAS(8,8)'s Sr
//!   and Si spectra are dense to 1e-9 of their largest, so a floor sits
//!   beside a kept mode whatever its value, and the difference's E⁽⁵⁾
//!   goes as the dropped and kept modes' gap to the −4th; at 3.5e-3 every
//!   class's nearest pair across the cut is at least 1.4e-3 of its largest
//!   apart (Sr's 2.6e-3 and 4.0e-3), and the truncation estimated from the
//!   difference at 2h is 3e-12. Sr, Si and Sir drop S's exact null
//!   modes on every case, and a raw direction in the RDMs lifts them at
//!   first order, where the energy has no derivative; so the RDMs move
//!   instead along an active rotation of all their axes, `exp(t X)`, X a
//!   random antisymmetric matrix of unit norm, which keeps every metric's
//!   spectrum (the C++ ladder's direction), and the rest of the fields, f3
//!   among them, and B raw. The bars are dotted with the curve's tangent.
//!   Neither the curve nor the raw fields move a metric, so every count
//!   is constant over the stencil (the generator asserts it). The dropped
//!   counts at the undisplaced inputs are the guard with the energy, and
//!   every class's energy and count are `class_energies`' within 1e-13,
//!   the one code path forward. PC needs no mixing off the goldens'
//!   symmetric points (`nevpt2_sc_adjoint_device.rs`'s): its tuple energy
//!   is a quadratic form in its row, smooth where the row vanishes.
//! - **Each of the eight classes in batches of three against itself
//!   whole** on the three cases: every bar within 1e-13 of the largest bar,
//!   the same sums reassociated by a gemm's blocking alone; and the
//!   returned energy against `class_energy`'s within 1e-13, its amplitudes
//!   within 1e-10 (the forward's batched bars, `nevpt2_pc_device.rs`).
//! - **PC's invariance**: with the orbital energies of the first two core
//!   orbitals forced equal, and of the first two virtuals, every class is
//!   invariant to their rotation, so A's entry for each pair, ⟨Λ, ∂B⟩ along
//!   `C exp(κ)` (`docs/nevpt2_gradient.md`, "The reverse pass and the
//!   orbital source term"), is round-off: within 1e-12 of A's largest
//!   entry over the core–core and virtual–virtual pairs, on CAS(4,4).
//! - **The energy's refusals come back unchanged**, `nevpt2_pc_device.rs`'
//!   cases: a zeroed state's RDMs refused by the whole call with
//!   `class_energies`' kind and message (Sr's metric has no positive
//!   eigenvalue), and Sr with every virtual at one mode's pole, and just
//!   beside it, refused by the class's reverse with `class_energy`'s.
//! - **The fixed walk at its own multipliers is the reverse**: the case
//!   below says how.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use crate::common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use common::fd;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{GpuResources, Stream, part, part_mut, syevd_lwork};
use fb_io::npy::read_npy;
use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
use fb_mcscf::nevpt2::pc::{
    ClassEnergies, ClassEnergy, class_energies, class_energies_scratch, class_energy, scratch,
};
use fb_mcscf::nevpt2::pc_adjoint::{
    Held, adjoint_scratch, class_energies_adjoint, class_energies_adjoint_scratch,
    class_energy_adjoint, class_energy_walk, matrices_len,
};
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
/// The energy and dropped counts at the undisplaced inputs against the
/// stored ones.
const GUARD: f64 = 1e-12;
/// In batches against whole: the bars, relative to the largest; the
/// energy; the amplitudes. The whole call's energies against the
/// forward's.
const BATCHED: f64 = 1e-13;
const AMPLITUDES: f64 = 1e-10;
const FORWARD: f64 = 1e-13;
/// An inactive pair's A at equal orbital energies, relative to A's
/// largest entry.
const INVARIANT: f64 = 1e-12;
/// The floor's case's conditioning floor.
const FLOOR: f64 = 3.5e-3;

/// The classes each checked alone against its own difference.
const CLASSES: [Class; 5] = [
    Class::Sijrs,
    Class::Sijr,
    Class::Srsi,
    Class::Srs,
    Class::Sij,
];

/// A case: its key, its golden directory, its core orbitals frozen (the
/// lowest) and its conditioning floor.
struct Variant {
    key: &'static str,
    case: &'static str,
    frozen: usize,
    floor: f64,
}

/// The cases each of `CLASSES` is checked on alone.
const ALONE: [Variant; 2] = [
    Variant {
        key: "cas44",
        case: "n2_ccpvdz_cas44_df",
        frozen: 0,
        floor: 0.0,
    },
    Variant {
        key: "cas44_casscf",
        case: "n2_ccpvdz_cas44_casscf_df",
        frozen: 0,
        floor: 0.0,
    },
];

/// The cases the whole call is checked on (the module's "The whole
/// call"), the floor's last.
const WHOLE: [Variant; 3] = [
    Variant {
        key: "whole/cas44",
        case: "n2_ccpvdz_cas44_df",
        frozen: 0,
        floor: 0.0,
    },
    Variant {
        key: "whole/cas44_casscf_frozen",
        case: "n2_ccpvdz_cas44_casscf_df",
        frozen: 1,
        floor: 0.0,
    },
    Variant {
        key: "whole/cas88_floor",
        case: "n2_ccpvdz_cas88_df",
        frozen: 0,
        floor: FLOOR,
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
/// e_virt; and B over every orbital, `[p][q][Q]`, the frozen core first,
/// then core, active, virtual.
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
/// The RDMs' places in `FIELDS` and their ranks.
const RDMS: [(usize, usize); 3] = [(5, 2), (6, 4), (7, 6)];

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
/// it) zero; the frozen core's columns out of `h1e_v_si`, `h1e_v_sir` and
/// `e_core`.
fn load(v: &Variant) -> (Counts, Point) {
    let dir = case_dir(v.case);
    let (aa_shape, _) = must(&dir, "B_aa");
    let (cv_shape, _) = must(&dir, "B_cv");
    let f = v.frozen;
    let counts = Counts {
        aux: aa_shape[0],
        core: cv_shape[1] - f,
        act: aa_shape[1],
        virt: cv_shape[2],
    };
    let mut fields: Vec<Vec<f64>> = FIELDS.iter().map(|f| must(&dir, f).1).collect();
    for k in [3, 4, 10] {
        let nc = cv_shape[1];
        fields[k] = fields[k]
            .chunks(nc)
            .flat_map(|row| row[f..].iter().copied())
            .collect();
    }
    let (nc, n, q) = (cv_shape[1], counts.act, counts.aux);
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

/// The active rotation's generator of `seed`: a random antisymmetric
/// `n × n` matrix of unit Frobenius norm, row-major.
fn generator(seed: u64, n: usize) -> Vec<f64> {
    let a = fd::direction(seed * 100 + 50, n * n);
    let x: Vec<f64> = (0..n * n).map(|k| a[k] - a[(k % n) * n + k / n]).collect();
    let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
    x.iter().map(|v| v / norm).collect()
}

/// `exp(t x)`, `n × n` row-major, by its series to round-off.
fn expm(x: &[f64], t: f64, n: usize) -> Vec<f64> {
    let mut out: Vec<f64> = (0..n * n)
        .map(|k| if k / n == k % n { 1.0 } else { 0.0 })
        .collect();
    let mut term = out.clone();
    for k in 1..40 {
        term = (0..n * n)
            .map(|e| {
                (0..n)
                    .map(|z| term[(e / n) * n + z] * x[z * n + e % n])
                    .sum::<f64>()
                    * t
                    / k as f64
            })
            .collect();
        for (o, v) in out.iter_mut().zip(&term) {
            *o += v;
        }
        if term.iter().all(|v| v.abs() < 1e-20) {
            break;
        }
    }
    out
}

/// `Σ_q r[p, q] a[.., q, ..]` on axis `axis` of `a`, of rank `rank` over
/// `n`.
fn on_axis(a: &[f64], r: &[f64], n: usize, rank: usize, axis: usize) -> Vec<f64> {
    let inner = n.pow((rank - 1 - axis) as u32);
    let mut out = vec![0.0; a.len()];
    for (at, o) in out.iter_mut().enumerate() {
        let p = (at / inner) % n;
        let base = at - p * inner;
        *o = (0..n).map(|q| r[p * n + q] * a[base + q * inner]).sum();
    }
    out
}

/// The point along `seed`'s curve at `t`: the RDMs rotated on every axis
/// by `exp(t X)`, the rest moved by `t` times `seed`'s raw direction (the
/// module's "The whole call").
fn along(at: &Point, seed: u64, t: f64, n: usize) -> Point {
    let mut p = at.moved(&direction(seed, at), t);
    let r = expm(&generator(seed, n), t, n);
    for (k, rank) in RDMS {
        let mut a = at.fields[k].clone();
        for axis in 0..rank {
            a = on_axis(&a, &r, n, rank, axis);
        }
        p.fields[k] = a;
    }
    p
}

/// The curve's tangent at `t = 0`: the RDMs' `Σ_axes X` on each, the rest
/// the raw direction.
fn tangent(at: &Point, seed: u64, n: usize) -> Point {
    let mut d = direction(seed, at);
    let x = generator(seed, n);
    for (k, rank) in RDMS {
        let a = &at.fields[k];
        let mut sum = vec![0.0; a.len()];
        for axis in 0..rank {
            for (s, v) in sum.iter_mut().zip(on_axis(a, &x, n, rank, axis)) {
                *s += v;
            }
        }
        d.fields[k] = sum;
    }
    d
}

/// `full`'s corner `[x0, x0 + nx) × [y0, y0 + ny)`, `[x][y][Q]`, or its
/// swap `[y][x][Q]`, over `n_mo` orbitals.
fn corner(
    full: &[f64],
    (q, n_mo): (usize, usize),
    (x0, nx): (usize, usize),
    (y0, ny): (usize, usize),
    swap: bool,
) -> Vec<f64> {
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
    /// `p` on the card, `frozen` core orbitals before `c`'s frame.
    fn new(budget: &Budget<'_>, stream: &Stream, c: &Counts, frozen: usize, p: &Point) -> OnCard {
        let (nc, n, nv) = (c.core, c.act, c.virt);
        let (f, a, v) = (frozen, frozen + nc, frozen + nc + n);
        let on = (c.aux, v + nv);
        let up = |v: &[f64]| upload(budget, stream, v);
        let blocks = MoBlocks {
            aa: up(&corner(&p.b, on, (a, n), (a, n), false)),
            ca: up(&corner(&p.b, on, (f, nc), (a, n), false)),
            va: up(&corner(&p.b, on, (v, nv), (a, n), false)),
            cv: up(&corner(&p.b, on, (f, nc), (v, nv), false)),
            vc: up(&corner(&p.b, on, (f, nc), (v, nv), true)),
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

/// syevd's work at every order up to the largest basis, `max(n_act³, 2
/// n_act²)`.
fn lwork(gpu: &GpuResources, c: &Counts) -> usize {
    let d = c.act.pow(3).max(2 * c.act.pow(2));
    syevd_lwork(1..=d, |k| gpu.syevd_lwork(k)).unwrap()
}

/// What a run is of: one class, or the eight.
#[derive(Clone, Copy)]
enum Of {
    One(Class),
    All,
}

/// The forward at `p`, whole: `class_energy` of one class, or
/// `class_energies`' eight and their total.
fn energy(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, frozen, floor): (&Counts, usize, f64),
    of: Of,
    p: &Point,
) -> Result<(Vec<ClassEnergy>, f64)> {
    let card = OnCard::new(budget, gpu.stream(), c, frozen, p);
    let batch = Batch::Width(0);
    let (dev, pinned) = match of {
        Of::One(class) => scratch(class, c, batch, lwork(gpu, c)).unwrap(),
        Of::All => class_energies_scratch(c, batch, lwork(gpu, c)).unwrap(),
    };
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let inputs = card.inputs(p);
    Ok(match of {
        Of::One(class) => {
            let got = class_energy(
                gpu,
                class,
                c,
                &card.blocks,
                &inputs,
                batch,
                floor,
                &mut host,
                &mut host_info,
                &mut work,
                &mut info,
            )?;
            let e = got.energy;
            (vec![got], e)
        }
        Of::All => {
            let ClassEnergies { classes, total } = class_energies(
                gpu,
                c,
                &card.blocks,
                &inputs,
                batch,
                floor,
                &mut host,
                &mut host_info,
                &mut work,
                &mut info,
            )?;
            (classes.to_vec(), total)
        }
    })
}

/// The reverse at `p` at `batch`: the forward's answer, its total, and
/// the bars, each field's in `FIELDS`' order, then Λ.
fn adjoint(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, frozen, floor): (&Counts, usize, f64),
    of: Of,
    p: &Point,
    batch: Batch,
) -> Result<(Vec<ClassEnergy>, f64, Vec<Vec<f64>>)> {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, frozen, p);
    let lens: Vec<usize> = p.fields[..10].iter().map(Vec::len).collect();
    let mut bufs: Vec<DeviceBuf<f64>> = lens
        .iter()
        .map(|&l| upload(budget, stream, &vec![0.0; l]))
        .collect();
    let mut lambda = upload(budget, stream, &vec![0.0; p.b.len()]);
    let mut e_core = vec![0.0; c.core];
    let mut e_virt = vec![0.0; c.virt];
    let (dev, pinned) = match of {
        Of::One(class) => adjoint_scratch(class, c, batch, lwork(gpu, c)).unwrap(),
        Of::All => class_energies_adjoint_scratch(c, batch, lwork(gpu, c)).unwrap(),
    };
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let (classes, total) = {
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
        let mut lambda = part_mut(&mut lambda, 0, len);
        let inputs = card.inputs(p);
        match of {
            Of::One(class) => {
                let got = class_energy_adjoint(
                    gpu,
                    class,
                    c,
                    &card.blocks,
                    &inputs,
                    batch,
                    floor,
                    &mut bars,
                    (&mut lambda, frozen),
                    &mut host,
                    &mut host_info,
                    &mut work,
                    &mut info,
                )?;
                let e = got.energy;
                (vec![got], e)
            }
            Of::All => {
                let ClassEnergies { classes, total } = class_energies_adjoint(
                    gpu,
                    c,
                    &card.blocks,
                    &inputs,
                    batch,
                    floor,
                    &mut bars,
                    (&mut lambda, frozen),
                    &mut host,
                    &mut host_info,
                    &mut work,
                    &mut info,
                )?;
                (classes.to_vec(), total)
            }
        }
    };
    let mut out: Vec<Vec<f64>> = bufs
        .iter()
        .zip(&lens)
        .map(|(b, &l)| download(budget, stream, b, l))
        .collect();
    out.push(e_core);
    out.push(e_virt);
    out.push(download(budget, stream, &lambda, p.b.len()));
    Ok((classes, total, out))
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

/// `⟨bars, d⟩` against the difference `diff` within `DIFFERENCE` of the
/// largest term: the off and the largest.
fn against(bars: &[Vec<f64>], d: &Point, diff: f64) -> (f64, f64, f64) {
    let t = terms(bars, d);
    let sum: f64 = t.iter().sum();
    let largest = t.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    (sum, (sum - diff).abs(), largest)
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_classs_bars_match_the_difference_of_its_energy() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let mut seen = 0;
    for v in &ALONE {
        let (c, at) = load(v);
        let run = (&c, v.frozen, v.floor);
        for class in CLASSES {
            let reference = fd::read(TEST, &TAKEN, &key(v.key, class));
            let (got, _, bars) =
                adjoint(&budget, &gpu, run, Of::One(class), &at, Batch::Width(0)).unwrap();
            let dropped = got[0].dropped as f64;
            fd::guard(TEST, &reference, &[got[0].energy, dropped], GUARD);
            for (u, &seed) in TAKEN.directions.iter().enumerate() {
                let diff = reference.difference[u][0];
                let (sum, off, largest) = against(&bars, &direction(seed, &at), diff);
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
    assert_eq!(seen, 2 * ALONE.len() * CLASSES.len());
}

/// The whole call's guard values: the total, then each class's dropped
/// count.
fn whole_value(classes: &[ClassEnergy], total: f64) -> Vec<f64> {
    std::iter::once(total)
        .chain(classes.iter().map(|k| k.dropped as f64))
        .collect()
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_whole_calls_bars_match_the_difference_of_the_energy() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let mut seen = 0;
    for v in &WHOLE {
        let (c, at) = load(v);
        let run = (&c, v.frozen, v.floor);
        let reference = fd::read(TEST, &TAKEN, v.key);
        let (forward, forward_total) = energy(&budget, &gpu, run, Of::All, &at).unwrap();
        let (got, total, bars) =
            adjoint(&budget, &gpu, run, Of::All, &at, Batch::Width(0)).unwrap();
        fd::guard(TEST, &reference, &whole_value(&got, total), GUARD);
        for (class, (a, b)) in Class::ALL.iter().zip(got.iter().zip(&forward)) {
            eprintln!(
                "{} {class:?}: energy {:.12e}, dropped {}, cut {:.1e}, kept {:.1e}",
                v.key, a.energy, a.dropped, a.cut, a.kept
            );
            assert!(
                (a.energy - b.energy).abs() <= FORWARD && a.dropped == b.dropped,
                "{} {class:?}: the reverse's energy {:e} and count {} against the forward's {:e} \
                 and {}",
                v.key,
                a.energy,
                a.dropped,
                b.energy,
                b.dropped
            );
        }
        assert!((total - forward_total).abs() <= FORWARD);
        if v.floor > 0.0 {
            // The floor drops a real mode, far above any round-off cut.
            assert!(
                got.iter().any(|k| k.cut > 1e-9),
                "{}'s floor drops no real mode",
                v.key
            );
        }
        for (u, &seed) in TAKEN.directions.iter().enumerate() {
            let diff = reference.difference[u][0];
            let (sum, off, largest) = against(&bars, &tangent(&at, seed, c.act), diff);
            eprintln!(
                "{} direction {u}: ⟨bars, d⟩ {sum:.12e}, difference {diff:.12e}, off {off:.1e} of \
                 the largest term {largest:.1e}",
                v.key
            );
            assert!(
                off <= DIFFERENCE * largest,
                "{} along direction {u} is {off:e} off the difference, past {DIFFERENCE:e} of \
                 {largest:e}",
                v.key
            );
            seen += 1;
        }
    }
    assert_eq!(seen, 2 * WHOLE.len());
}

/// Slow (#4148): `the_whole_calls_bars_match_the_difference_of_the_energy` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_class_in_batches_of_three_is_itself_whole() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for v in &WHOLE {
        let (c, at) = load(v);
        let run = (&c, v.frozen, v.floor);
        for class in Class::ALL {
            let one = Of::One(class);
            let (forward, _) = energy(&budget, &gpu, run, one, &at).unwrap();
            let (whole, _, wb) = adjoint(&budget, &gpu, run, one, &at, Batch::Width(0)).unwrap();
            let (three, _, tb) = adjoint(&budget, &gpu, run, one, &at, Batch::Width(3)).unwrap();
            let forward = &forward[0];
            for got in [&whole[0], &three[0]] {
                let de = got.energy - forward.energy;
                assert!(
                    de.abs() < BATCHED && got.dropped == forward.dropped,
                    "{} {class:?}'s reverse gives {de:e} off the forward's, dropping {} of its {}",
                    v.key,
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
            // CAS(4,4)'s Si has no perturber and so no bar.
            assert!(
                largest > 0.0 || forward.energy == 0.0,
                "{} {class:?} has no bar",
                v.key
            );
            assert!(
                worst <= BATCHED * largest,
                "{} {class:?}'s bars in batches of three are {worst:e} off whole",
                v.key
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
    let v = &ALONE[0];
    let (c, mut at) = load(v);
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
    for class in Class::ALL {
        let run = (&c, v.frozen, v.floor);
        let (got, _, bars) =
            adjoint(&budget, &gpu, run, Of::One(class), &at, Batch::Width(0)).unwrap();
        let a = orbital_gradient(&at.b, &bars[12], n_mo, c.aux);
        let inactive = |p: usize, q: usize| (p < nc && q < nc) || (p >= nc + n && q >= nc + n);
        let largest = (0..n_mo * n_mo)
            .filter(|&k| inactive(k / n_mo, k % n_mo))
            .fold(0.0_f64, |m, k| m.max(a[k].abs()));
        // CAS(4,4)'s Si has no perturber and so no A.
        if got[0].energy == 0.0 && largest == 0.0 {
            continue;
        }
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

/// `forward` and `reverse` both refused, with one kind and message.
fn same_refusal(what: &str, forward: Result<()>, reverse: Result<()>) -> Error {
    let f = forward.expect_err(what);
    let r = reverse.expect_err(what);
    eprintln!("{what}: {r}");
    assert_eq!(
        (r.kind, &r.message),
        (f.kind, &f.message),
        "{what}: the reverse's refusal is not the energy's"
    );
    r
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_energys_refusals_come_back_unchanged() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let v = &ALONE[0];
    let (c, at) = load(v);
    let run = (&c, v.frozen, v.floor);
    let batch = Batch::Width(0);

    // A zeroed state's RDMs: Sr's metric has no positive eigenvalue.
    let mut zeroed = at.clone();
    for f in &mut zeroed.fields[5..10] {
        f.fill(0.0);
    }
    let error = same_refusal(
        "a zeroed state",
        energy(&budget, &gpu, run, Of::All, &zeroed).map(drop),
        adjoint(&budget, &gpu, run, Of::All, &zeroed, batch).map(drop),
    );
    assert!(error.message.contains("Sr"), "{error} names no Sr");

    // λ from Sr's amplitudes at two shifts, every virtual at 10 Eh and
    // at 11 (`nevpt2_pc_device.rs`' poles): its largest amplitude's mode.
    let nv = c.virt;
    let shifted = |e: f64| {
        let mut p = at.clone();
        p.fields[11] = vec![e; nv];
        p
    };
    let sr = |p: &Point| energy(&budget, &gpu, run, Of::One(Class::Sr), p);
    let g10 = sr(&shifted(10.0)).unwrap().0.remove(0).g;
    let g11 = sr(&shifted(11.0)).unwrap().0.remove(0).g;
    let t = (0..g11.len())
        .max_by(|&a, &b| g11[a].abs().total_cmp(&g11[b].abs()))
        .unwrap();
    let lambda = g11[t] / (g10[t] - g11[t]) - 10.0;
    let y = g11[t] * (lambda + 11.0);
    let reverse = |p: &Point| adjoint(&budget, &gpu, run, Of::One(Class::Sr), p, batch);
    for (what, e, says) in [
        ("a pole at round-off", -lambda, "round-off"),
        ("an intruder", 1e-3 * y.abs() - lambda, "intruder"),
    ] {
        let p = shifted(e);
        let error = same_refusal(what, sr(&p).map(drop), reverse(&p).map(drop));
        assert!(error.message.contains(says), "{error}");
    }
}

/// The five-point differences along `TAKEN`'s directions, and the guard
/// values: of each of `CLASSES` alone on `ALONE`'s cases, its energy and
/// dropped count; and of the whole call on `WHOLE`'s along the curves,
/// its total and every class's dropped count (`docs/testing.md`,
/// "Finite-difference references are generated, not recomputed"). The
/// dropped counts are constant over every stencil.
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
    let five = |f: &dyn Fn(f64) -> f64| {
        let f: Vec<f64> = [-2.0, -1.0, 1.0, 2.0].iter().map(|t| f(t * h)).collect();
        vec![(f[0] - 8.0 * f[1] + 8.0 * f[2] - f[3]) / (12.0 * h)]
    };
    let mut cases = BTreeMap::new();
    for v in &ALONE {
        let (c, at) = load(v);
        let run = (&c, v.frozen, v.floor);
        for class in CLASSES {
            let one = Of::One(class);
            let undisplaced = energy(&budget, &gpu, run, one, &at).unwrap().0.remove(0);
            let e = |p: &Point| {
                let got = energy(&budget, &gpu, run, one, p).unwrap().0.remove(0);
                assert_eq!(
                    got.dropped, undisplaced.dropped,
                    "{} {class:?}'s kept rank moves along the stencil",
                    v.key
                );
                got.energy
            };
            let difference = TAKEN
                .directions
                .iter()
                .map(|&seed| {
                    let d = direction(seed, &at);
                    five(&|t| e(&at.moved(&d, t)))
                })
                .collect();
            cases.insert(
                key(v.key, class),
                fd::Case {
                    value: vec![undisplaced.energy, undisplaced.dropped as f64],
                    difference,
                },
            );
        }
    }
    for v in &WHOLE {
        let (c, at) = load(v);
        let run = (&c, v.frozen, v.floor);
        let (classes, total) = energy(&budget, &gpu, run, Of::All, &at).unwrap();
        let counts: Vec<usize> = classes.iter().map(|k| k.dropped).collect();
        let e = |p: &Point| {
            let (got, total) = energy(&budget, &gpu, run, Of::All, p).unwrap();
            let moved: Vec<usize> = got.iter().map(|k| k.dropped).collect();
            assert_eq!(
                moved, counts,
                "{}'s kept ranks move along the stencil",
                v.key
            );
            total
        };
        let difference = TAKEN
            .directions
            .iter()
            .map(|&seed| five(&|t| e(&along(&at, seed, t, c.act))))
            .collect();
        eprintln!("{}: total {total:.12e}, dropped {counts:?}", v.key);
        cases.insert(
            v.key.to_owned(),
            fd::Case {
                value: whole_value(&classes, total),
                difference,
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}

/// The fixed walk's bars against the reverse's, relative to the largest.
const FIXED: f64 = 1e-12;

/// `class_energy_walk` of `class` at `p`, whole: with `fixed` none the own
/// walk, its S, K and S₁ into `keep`; with it the fixed walk at the held
/// set and, when `mats`, the held matrices. The energy, what it ran at,
/// and the bars as `adjoint`'s.
fn walk(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, frozen, floor): (&Counts, usize, f64),
    (class, p): (Class, &Point),
    fixed: Option<(&Held, Option<&DeviceBuf<f64>>)>,
    keep: Option<&mut DeviceBuf<f64>>,
) -> (ClassEnergy, Held, Vec<Vec<f64>>) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, frozen, p);
    let lens: Vec<usize> = p.fields[..10].iter().map(Vec::len).collect();
    let mut bufs: Vec<DeviceBuf<f64>> = lens
        .iter()
        .map(|&l| upload(budget, stream, &vec![0.0; l]))
        .collect();
    let mut lambda = upload(budget, stream, &vec![0.0; p.b.len()]);
    let mut e_core = vec![0.0; c.core];
    let mut e_virt = vec![0.0; c.virt];
    let batch = Batch::Width(0);
    let (dev, pinned) = adjoint_scratch(class, c, batch, lwork(gpu, c)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut info = budget.device::<i32>(0, 1);
    let mut host_info = Some(budget.pinned::<i32>(0, 1));
    let len = matrices_len(class, c);
    let (got, held) = {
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
        let mut lambda = part_mut(&mut lambda, 0, p.b.len());
        let inputs = card.inputs(p);
        let fixed = fixed.map(|(h, m)| (h, m.map(|m| part(m, 0, len))));
        let mut keep = keep.map(|k| part_mut(k, 0, len));
        class_energy_walk(
            gpu,
            class,
            c,
            &card.blocks,
            &inputs,
            (batch, floor),
            fixed,
            &mut bars,
            (&mut lambda, frozen),
            (keep.as_mut(), true),
            (&mut host, &mut host_info),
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
    (got, held, out)
}

/// **The fixed walk at its own multipliers is the reverse** (#3985): on
/// the CASSCF's CAS(4,4), whose Sijr, Srsi, Srs and Sij drop no mode, and
/// on CAS(8,8) at the floor's 3.5e-3, where every class but Sijrs drops
/// real modes and so the fixed walk's span bar, at the held V and σ, is
/// in its bars. Per class, the own walk's report held, its S, K and S₁
/// kept: the fixed walk at them, and at its own inputs' rebuilt S, K and
/// S₁, against `class_energy_adjoint`'s bars, every bar within 1e-12 of
/// the largest. With the matrices held it is the reverse's arithmetic,
/// the same sums; rebuilt, the builders' atomics move S, K and S₁ by
/// ε of themselves, and with U and the multipliers held no solve
/// amplifies it, so the bars move by about ε of the largest. The energy
/// at the held set is the reverse's.
///
/// Slow (#4148): `the_whole_calls_bars_match_the_difference_of_the_energy` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_fixed_walk_at_its_own_multipliers_is_the_reverse() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let four = [Class::Sijr, Class::Srsi, Class::Srs, Class::Sij];
    let seven = [
        Class::Sr,
        Class::Si,
        Class::Sijr,
        Class::Srsi,
        Class::Srs,
        Class::Sij,
        Class::Sir,
    ];
    for (v, classes, drops) in [(&ALONE[1], &four[..], false), (&WHOLE[2], &seven[..], true)] {
        let (c, at) = load(v);
        let run = (&c, v.frozen, v.floor);
        for &class in classes {
            let (reference, _, rb) =
                adjoint(&budget, &gpu, run, Of::One(class), &at, Batch::Width(0)).unwrap();
            let reference = &reference[0];
            let mut mats = budget.device::<f64>(0, matrices_len(class, &c));
            let (own, held, ob) = walk(&budget, &gpu, run, (class, &at), None, Some(&mut mats));
            let m = held.lambda.len();
            assert_eq!(
                own.dropped > 0,
                drops,
                "{} {class:?} drops {} modes",
                v.key,
                own.dropped
            );
            assert_eq!(held.sigma.len() - m, own.dropped);
            assert_eq!(held.y.len(), held.y_bar.len());
            let shares = if class == Class::Srsi { 2 } else { 1 };
            assert_eq!(held.y.len(), shares * held.delta.len() * m);
            let largest = rb.iter().flatten().fold(0.0_f64, |x, b| x.max(b.abs()));
            assert!(largest > 0.0, "{} {class:?} has no bar", v.key);
            let fixed = walk(
                &budget,
                &gpu,
                run,
                (class, &at),
                Some((&held, Some(&mats))),
                None,
            );
            let rebuilt = walk(&budget, &gpu, run, (class, &at), Some((&held, None)), None);
            for (what, got, bars) in [
                ("own", &own, &ob),
                ("fixed", &fixed.0, &fixed.2),
                ("rebuilt", &rebuilt.0, &rebuilt.2),
            ] {
                let worst = rb
                    .iter()
                    .flatten()
                    .zip(bars.iter().flatten())
                    .fold(0.0_f64, |x, (a, b)| x.max((a - b).abs()));
                let de = (got.energy - reference.energy).abs();
                eprintln!(
                    "{} {class:?} {what}: bars {worst:.1e} off the reverse's, of the largest \
                     {largest:.1e}; energy {de:.1e} off; dropped {}",
                    v.key, got.dropped
                );
                assert!(
                    worst <= FIXED * largest,
                    "{} {class:?}'s {what} walk is {worst:e} off the reverse's bars, of {largest:e}",
                    v.key
                );
                assert!(
                    de <= FIXED * reference.energy.abs() && got.dropped == reference.dropped,
                    "{} {class:?}'s {what} walk's energy is {de:e} off",
                    v.key
                );
            }
        }
    }
}
