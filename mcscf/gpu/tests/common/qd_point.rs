//! The QD-NEVPT2 couplings' test points, shared by
//! `nevpt2_qd_adjoint_device.rs` and `nevpt2_qd_hvp_device.rs`:
//! `qd_nevpt2/`'s golden inputs (`mcscf/gpu/tests/data/README.md`,
//! "`qd_nevpt2/`"), the shared B blocks, active integrals and orbital
//! energies and every ordered pair's transition dm1, dm2, dm3, f3ca and
//! f3ac, loaded as a [`Point`] and put on GPU 0 as an [`OnCard`]; the
//! forward's elements and L = Σ_MN W_MN C_MN over them; and the bars' buffers.
//!
//! **The points are moved off their symmetric ones.** At a golden point a
//! perturber whose slab row a state's own RDMs annihilate has a norm N^J
//! of rounding size, which the guard keeps (#3430), and where the
//! transition norm beside it does not vanish the coupling is not
//! differentiable (`nevpt2_qd_adjoint_device.rs` says what it measured).
//! So [`load`] mixes each case's correlated core and virtual orbitals by a
//! fixed random rotation ([`MIXED_SEEDS`]; B's indices, the `h1e_v`'s rows
//! and columns; the orbital energies kept), and displaces B (symmetric in
//! its orbital pair) and the three `h1e_v` by a fixed random amount within
//! [`SKEW`] of each one's largest element. Every amount is host-seeded, so
//! nothing depends on a backend.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::path::{Path, PathBuf};

use super::fd;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, Stream, part};
use fb_io::npy::read_npy;
use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
use fb_mcscf::nevpt2::qd::sc_effective_hamiltonian;
use fb_mcscf::nevpt2::sc::{Batch, ClassEnergies, EnergyInputs, class_energies_scratch};

/// The seeds of a case's core and virtual rotations.
pub const MIXED_SEEDS: [u64; 2] = [777, 778];
/// The displacement of B and the `h1e_v` off the symmetric point, of each
/// one's largest element, and its seed.
pub const SKEW: f64 = 1e-2;
pub const SKEW_SEED: u64 = 33_243;

pub fn case_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/qd_nevpt2")
        .join(name)
}

/// `data`, row-major of extents `dims`, with out axis `k` its axis
/// `axes[k]`, row-major.
pub fn permuted(data: &[f64], dims: &[usize], axes: &[usize]) -> Vec<f64> {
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
pub fn must(dir: &Path, name: &str) -> (Vec<usize>, Vec<f64>) {
    let a = read_npy(&dir.join(format!("{name}.npy")))
        .unwrap_or_else(|e| panic!("{dir:?} carries {name}: {e}"));
    // Fortran order is row-major over the reversed extents.
    let reversed: Vec<usize> = a.shape.iter().rev().copied().collect();
    let axes: Vec<usize> = (0..reversed.len()).rev().collect();
    (a.shape, permuted(&a.data, &reversed, &axes))
}

pub fn upload(budget: &Budget<'_>, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let len = values.len().max(1);
    let mut buf = budget.device::<f64>(0, len);
    let mut staged = budget.pinned::<f64>(0, len);
    staged[..values.len()].copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

pub fn download(budget: &Budget<'_>, stream: &Stream, buf: &Part<'_, f64>) -> Vec<f64> {
    let len = buf.len();
    let host = budget.pinned::<f64>(0, len.max(1));
    let host = stream.download(host, buf).unwrap().sync().unwrap();
    host[..len].to_vec()
}

pub fn ledger() -> Ledger {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Ledger::new(caps, Backing::Real, vec![0], false)
}

/// The shared fields, in this order, then each ordered pair's `RDMS`.
pub const SHARED: [&str; 7] = [
    "h1e",
    "h2e",
    "h1e_v_Sr",
    "h1e_v_Si",
    "h1e_v_Sir",
    "e_core",
    "e_virt",
];
pub const RDMS: [&str; 5] = ["dm1", "dm2", "dm3", "f3ca", "f3ac"];

/// A point: the shared fields, then each ordered pair `[I n + J]`'s five
/// RDMs, laid in `fields`; and B over every orbital, `[p][q][Q]`.
#[derive(Clone)]
pub struct Point {
    pub n: usize,
    pub fields: Vec<Vec<f64>>,
    pub b: Vec<f64>,
}

impl Point {
    /// `self + t d`.
    pub fn moved(&self, d: &Point, t: f64) -> Point {
        let add = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x + t * y).collect();
        Point {
            n: self.n,
            fields: self
                .fields
                .iter()
                .zip(&d.fields)
                .map(|(a, b)| add(a, b))
                .collect(),
            b: add(&self.b, &d.b),
        }
    }

    /// The field index of pair `(i, j)`'s RDM `k`.
    pub fn rdm(&self, i: usize, j: usize, k: usize) -> usize {
        SHARED.len() + (i * self.n + j) * RDMS.len() + k
    }
}

/// A case's mixed point and counts.
pub fn load(name: &str) -> (Counts, Point) {
    let dir = case_dir(name);
    let (aa_shape, _) = must(&dir, "B_aa");
    let (cv_shape, _) = must(&dir, "B_cv");
    let counts = Counts {
        aux: aa_shape[0],
        core: cv_shape[1],
        act: aa_shape[1],
        virt: cv_shape[2],
    };
    let n = must(&dir, "casci_energies").0[0];
    let mut fields: Vec<Vec<f64>> = SHARED.iter().map(|f| must(&dir, f).1).collect();
    for p in 0..n * n {
        let pair = dir.join(format!("pair_{}_{}", p / n, p % n));
        fields.extend(RDMS.iter().map(|k| must(&pair, k).1));
    }
    // B over every orbital: the golden blocks at their corners, the rest
    // (no class reads it) zero.
    let (nc, a, nv, q) = (counts.core, counts.act, counts.virt, counts.aux);
    let n_mo = nc + a + nv;
    let mut b = vec![0.0; n_mo * n_mo * q];
    for (block, x0, y0) in [
        ("B_aa", nc, nc),
        ("B_ca", 0, nc),
        ("B_va", nc + a, nc),
        ("B_cv", 0, nc + a),
    ] {
        let (shape, data) = must(&dir, block);
        let (nx, ny) = (shape[1], shape[2]);
        for l in 0..q {
            for x in 0..nx {
                for y in 0..ny {
                    b[((x0 + x) * n_mo + y0 + y) * q + l] = data[(l * nx + x) * ny + y];
                }
            }
        }
    }
    let mut at = Point { n, fields, b };
    mix(&mut at, &counts);
    skew(&mut at, &counts);
    (counts, at)
}

/// `p` with B and the three `h1e_v` displaced by a fixed random amount,
/// uniform within `SKEW` of each one's largest element, B's symmetric in
/// its orbital pair (the module's "The points are moved off their
/// symmetric ones").
pub fn skew(p: &mut Point, c: &Counts) {
    let n_mo = c.core + c.act + c.virt;
    let q = c.aux;
    let uniform = |seed: u64, a: &[f64]| -> Vec<f64> {
        let largest = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let d = fd::direction(seed, a.len());
        let top = d.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        d.into_iter().map(|x| SKEW * largest * x / top).collect()
    };
    let d = uniform(SKEW_SEED, &p.b);
    for x in 0..n_mo {
        for y in 0..n_mo {
            for l in 0..q {
                let (a, b) = ((x * n_mo + y) * q + l, (y * n_mo + x) * q + l);
                p.b[a] += 0.5 * (d[a] + d[b]);
            }
        }
    }
    for f in 2..5 {
        let d = uniform(SKEW_SEED + f as u64, &p.fields[f]);
        for (x, y) in p.fields[f].iter_mut().zip(d) {
            *x += y;
        }
    }
}

/// A random orthogonal `m × m` matrix, row-major: `seed`'s rows by
/// Gram–Schmidt.
pub fn rotation(seed: u64, m: usize) -> Vec<f64> {
    let mut u = fd::direction(seed, m * m);
    for i in 0..m {
        for j in 0..i {
            let dot: f64 = (0..m).map(|k| u[i * m + k] * u[j * m + k]).sum();
            for k in 0..m {
                u[i * m + k] -= dot * u[j * m + k];
            }
        }
        let norm = (0..m).map(|k| u[i * m + k].powi(2)).sum::<f64>().sqrt();
        for k in 0..m {
            u[i * m + k] /= norm;
        }
    }
    u
}

/// `p` with its correlated core and its virtual orbitals each mixed by a
/// fixed random rotation (the module's "The points are moved off their
/// symmetric ones"): B's core
/// and virtual indices, `h1e_v_sr`'s rows, `h1e_v_si`'s columns and
/// `h1e_v_sir`'s both; the orbital energies kept.
pub fn mix(p: &mut Point, c: &Counts) {
    let (nc, a, nv, q) = (c.core, c.act, c.virt, c.aux);
    let n_mo = nc + a + nv;
    let (uc, uv) = (rotation(MIXED_SEEDS[0], nc), rotation(MIXED_SEEDS[1], nv));
    let mut u = vec![0.0; n_mo * n_mo];
    for k in 0..n_mo {
        u[k * n_mo + k] = 1.0;
    }
    for (at, m, r) in [(0, nc, &uc), (nc + a, nv, &uv)] {
        for x in 0..m {
            for y in 0..m {
                u[(at + x) * n_mo + at + y] = r[x * m + y];
            }
        }
    }
    // B'[p][q] = Σ u[p][p'] u[q][q'] B[p'][q'], one index at a time.
    let once = |b: &[f64], first: bool| -> Vec<f64> {
        let mut out = vec![0.0; b.len()];
        for x in 0..n_mo {
            for y in 0..n_mo {
                for z in 0..n_mo {
                    let (w, from) = if first {
                        (u[x * n_mo + z], (z * n_mo + y) * q)
                    } else {
                        (u[y * n_mo + z], (x * n_mo + z) * q)
                    };
                    if w != 0.0 {
                        let to = (x * n_mo + y) * q;
                        for l in 0..q {
                            out[to + l] += w * b[from + l];
                        }
                    }
                }
            }
        }
        out
    };
    p.b = once(&once(&p.b, true), false);
    // A matrix `rows × cols` with its rows and/or columns rotated.
    let turn =
        |m: &[f64], (rows, cols): (usize, usize), left: Option<&[f64]>, right: Option<&[f64]>| {
            let mut out = m.to_vec();
            if let Some(l) = left {
                out = (0..rows * cols)
                    .map(|k| {
                        (0..rows)
                            .map(|z| l[(k / cols) * rows + z] * out[z * cols + k % cols])
                            .sum()
                    })
                    .collect();
            }
            if let Some(r) = right {
                out = (0..rows * cols)
                    .map(|k| {
                        (0..cols)
                            .map(|z| r[(k % cols) * cols + z] * out[(k / cols) * cols + z])
                            .sum()
                    })
                    .collect();
            }
            out
        };
    p.fields[2] = turn(&p.fields[2], (nv, a), Some(&uv), None);
    p.fields[3] = turn(&p.fields[3], (a, nc), None, Some(&uc));
    p.fields[4] = turn(&p.fields[4], (nv, nc), Some(&uv), Some(&uc));
}

/// The direction of `seed`: each field and B a unit vector of its own,
/// but a transition's f3ca and f3ac, which nothing reads.
pub fn direction(seed: u64, at: &Point) -> Point {
    let mut d = Point {
        n: at.n,
        fields: at
            .fields
            .iter()
            .enumerate()
            .map(|(k, f)| fd::direction(seed * 1000 + k as u64, f.len()))
            .collect(),
        b: fd::direction(seed * 1000 + 999, at.b.len()),
    };
    for i in 0..at.n {
        for j in (0..at.n).filter(|&j| j != i) {
            for k in [3, 4] {
                let f = at.rdm(i, j, k);
                d.fields[f] = vec![0.0; at.fields[f].len()];
            }
        }
    }
    d
}

/// `full`'s corner `[x0, x0 + nx) × [y0, y0 + ny)`, `[x][y][Q]`, or its
/// swap `[y][x][Q]`, over `n_mo` orbitals.
pub fn corner(
    full: &[f64],
    (c, n_mo): (&Counts, usize),
    (x0, nx): (usize, usize),
    (y0, ny): (usize, usize),
    swap: bool,
) -> Vec<f64> {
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
pub struct OnCard {
    pub blocks: MoBlocks<DeviceBuf<f64>>,
    /// h1e, h2e, the three `h1e_v` and δ.
    pub shared: Vec<DeviceBuf<f64>>,
    /// Each ordered pair's five RDMs.
    pub rdms: Vec<Vec<DeviceBuf<f64>>>,
    pub e_core: Vec<f64>,
    pub e_virt: Vec<f64>,
}

impl OnCard {
    pub fn new(budget: &Budget<'_>, stream: &Stream, c: &Counts, p: &Point) -> OnCard {
        let (nc, a, nv) = (c.core, c.act, c.virt);
        let on = (c, nc + a + nv);
        let up = |v: &[f64]| upload(budget, stream, v);
        let blocks = MoBlocks {
            aa: up(&corner(&p.b, on, (nc, a), (nc, a), false)),
            ca: up(&corner(&p.b, on, (0, nc), (nc, a), false)),
            va: up(&corner(&p.b, on, (nc + a, nv), (nc, a), false)),
            cv: up(&corner(&p.b, on, (0, nc), (nc + a, nv), false)),
            vc: up(&corner(&p.b, on, (0, nc), (nc + a, nv), true)),
        };
        let identity: Vec<f64> = (0..a * a)
            .map(|k| if k / a == k % a { 1.0 } else { 0.0 })
            .collect();
        let mut shared: Vec<DeviceBuf<f64>> = p.fields[..5].iter().map(|f| up(f)).collect();
        shared.push(up(&identity));
        let rdms = (0..p.n * p.n)
            .map(|pair| {
                (0..RDMS.len())
                    .map(|k| up(&p.fields[p.rdm(pair / p.n, pair % p.n, k)]))
                    .collect()
            })
            .collect();
        OnCard {
            blocks,
            shared,
            rdms,
            e_core: p.fields[5].clone(),
            e_virt: p.fields[6].clone(),
        }
    }

    pub fn inputs(&self, p: &Point, i: usize, j: usize) -> EnergyInputs<'_> {
        let s = &self.shared;
        let r = &self.rdms[i * p.n + j];
        let len = |f: usize| p.fields[f].len();
        let rdm = |k: usize| part(&r[k], 0, len(p.rdm(i, j, k)));
        EnergyInputs {
            h1e: part(&s[0], 0, len(0)),
            h2e: part(&s[1], 0, len(1)),
            h1e_v_sr: part(&s[2], 0, len(2)),
            h1e_v_si: part(&s[3], 0, len(3)),
            h1e_v_sir: part(&s[4], 0, len(4)),
            dm1: rdm(0),
            dm2: rdm(1),
            dm3: rdm(2),
            f3ca: rdm(3),
            f3ac: rdm(4),
            delta: part(&s[5], 0, len(0)),
            e_core: &self.e_core,
            e_virt: &self.e_virt,
        }
    }

    pub fn pairs(&self, p: &Point) -> Vec<EnergyInputs<'_>> {
        (0..p.n * p.n)
            .map(|k| self.inputs(p, k / p.n, k % p.n))
            .collect()
    }
}

/// `sc_effective_hamiltonian`'s n² elements at `p`, the whole extent.
pub fn forward(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    p: &Point,
) -> Vec<ClassEnergies> {
    let card = OnCard::new(budget, gpu.stream(), c, p);
    let (dev, pinned) = class_energies_scratch(c, Batch::Width(0)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let pairs: Vec<Option<EnergyInputs<'_>>> = card.pairs(p).into_iter().map(Some).collect();
    sc_effective_hamiltonian(
        gpu,
        c,
        &card.blocks,
        &pairs,
        &[],
        Batch::Width(0),
        &mut host,
        &mut work,
    )
    .unwrap()
    .into_iter()
    .map(Option::unwrap)
    .collect()
}

/// L = Σ_MN W̄_MN C_MN.
pub fn functional(elements: &[ClassEnergies], w: &[f64]) -> f64 {
    elements.iter().zip(w).map(|(e, w)| w * e.total).sum()
}

/// One state's twelve bar buffers, zeroed, each its field's length: h1e,
/// h2e, the three `h1e_v`, then the five RDMs'.
pub fn bar_buffers(
    budget: &Budget<'_>,
    stream: &Stream,
    p: &Point,
) -> (Vec<DeviceBuf<f64>>, Vec<usize>) {
    let lens: Vec<usize> = (0..5)
        .map(|f| p.fields[f].len())
        .chain((0..RDMS.len()).map(|k| p.fields[p.rdm(0, 0, k)].len()))
        .collect();
    let bufs = lens
        .iter()
        .map(|&l| upload(budget, stream, &vec![0.0; l]))
        .collect();
    (bufs, lens)
}

/// The bars a call gives, laid as `Point`'s fields (each pair's transition
/// f3ca and f3ac zero), and Λ.
pub struct Bars {
    pub fields: Vec<Vec<f64>>,
    pub lambda: Vec<f64>,
}

/// The products ⟨bar, direction⟩, field by field, then B's.
pub fn terms(bars: &Bars, d: &Point) -> Vec<f64> {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut out: Vec<f64> = bars
        .fields
        .iter()
        .zip(&d.fields)
        .map(|(a, b)| dot(a, b))
        .collect();
    out.push(dot(&bars.lambda, &d.b));
    out
}
