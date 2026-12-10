//! `fb_mcscf::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint` on GPU
//! 0 (tier 4), from `qd_nevpt2/`'s golden inputs
//! (`mcscf/gpu/tests/data/README.md`, "`qd_nevpt2/`"): the shared B
//! blocks, active integrals and orbital energies, and every ordered pair's
//! transition dm1, dm2, dm3, f3ca and f3ac, on `h6_631g_sa2` and
//! `h8_ring_sto3g_sa3_polished`.
//!
//! - **The bars against the five-point difference of L = Σ_MN W̄_MN C_MN**,
//!   C the couplings `sc_effective_hamiltonian` gives and W̄ a fixed random
//!   non-symmetric n × n, along two random directions, each moving every
//!   shared field (h1e, h2e, the three `h1e_v`, the orbital energies),
//!   every state's own RDMs (dm1, dm2, dm3, f3ca, f3ac), every ordered
//!   pair's transition dm1, dm2 and dm3 (a transition's f3ca and f3ac are
//!   not read) and every element of B in the MO basis: ⟨bars, direction⟩,
//!   the pairs' bars those handed to the callback, plus ⟨Λ, direction of
//!   B⟩ against the committed difference
//!   (`tests/data/nevpt2_qd_adjoint_device_fd.json`, the generator below),
//!   within 1e-7 of the largest of its terms, the field-by-field products.
//!   L at the undisplaced point is the guard, within 1e-12 of the stored
//!   one, and the returned elements are `sc_effective_hamiltonian`'s within
//!   1e-13, the same walks.
//! - **The points are moved off their symmetric ones.** At a golden point
//!   a perturber whose slab row a state's own RDMs annihilate has a norm
//!   N^J of rounding size, which the guard keeps (#3430). Its amplitude
//!   c^J = −N / (Δ N + H) is then a ratio of two rounding-size numbers, and
//!   where the transition norm T̄ beside it does not vanish, the coupling
//!   T̄ c^J is not differentiable: on `h8_ring_sto3g_sa3_polished`, mixed
//!   as below, the difference along each field alone disagreed with h2e's
//!   bar and with every state's own dm2, dm3, f3ca and f3ac bar at the 1e-2
//!   level, the Dyall side of the own walks, while every transition RDM's,
//!   h1e's and B's agreed. So each case's correlated core and virtual
//!   orbitals are mixed by a fixed random rotation (B's indices, the
//!   `h1e_v`'s rows and columns; the orbital energies kept), as
//!   `nevpt2_sc_adjoint_device.rs`'s CAS(4,4) are, and B (symmetric in its
//!   orbital pair) and the three `h1e_v` are displaced by a fixed random
//!   amount within 1e-2 of each one's largest element: a rotation cannot
//!   mix the ring's one core orbital, and the displacement moves every slab
//!   row off the RDMs' null space. An adjoint check does not need a
//!   canonical or a physical point.
//! - **The step and the bar.** The step is the SC adjoint's, 3.90625e-6;
//!   the bar, 1e-7 of the largest term, is the difference's truncation `h⁴
//!   L⁽⁵⁾ / 30` and its rounding `~ ε |L| / h`, measured at most 1.1e-11
//!   against terms of 1.5e-2 and more.
//! - **At one root and W̄ = 1** the call is `class_energies_adjoint`: on
//!   each of `h6_631g_sa2`'s roots alone, every bar within 1e-12 of the
//!   largest of `class_energies_adjoint`'s, and the energies its.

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
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, Stream, part, part_mut};
use fb_io::npy::read_npy;
use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
use fb_mcscf::nevpt2::qd::sc_effective_hamiltonian;
use fb_mcscf::nevpt2::sc::{Batch, ClassEnergies, EnergyInputs, class_energies_scratch};
use fb_mcscf::nevpt2::sc_adjoint::{
    EnergyBars, class_energies_adjoint, class_energies_adjoint_scratch,
    sc_effective_hamiltonian_adjoint, sc_effective_hamiltonian_adjoint_scratch,
};

const TEST: &str = "nevpt2_qd_adjoint_device";
/// The step, the data's seed (W̄'s) and the directions' the reference was
/// taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: 3.90625e-6,
    seed: 33_240,
    directions: [33_241, 33_242],
};
/// The seeds of a case's core and virtual rotations.
const MIXED_SEEDS: [u64; 2] = [777, 778];
/// The displacement of B and the `h1e_v` off the symmetric point, of each
/// one's largest element, and its seed.
const SKEW: f64 = 1e-2;
const SKEW_SEED: u64 = 33_243;
/// ⟨bars, direction⟩ against the difference, relative to the largest term.
const DIFFERENCE: f64 = 1e-7;
/// L at the undisplaced point against the stored one.
const GUARD: f64 = 1e-12;
/// The returned elements against the forward's.
const FORWARD: f64 = 1e-13;
/// At one root and W̄ = 1 against `class_energies_adjoint`, relative to its
/// largest bar.
const ONE_ROOT: f64 = 1e-12;

/// The cases the bars are checked on.
const CASES: [&str; 2] = ["h6_631g_sa2", "h8_ring_sto3g_sa3_polished"];

fn case_dir(name: &str) -> PathBuf {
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

fn upload(budget: &Budget<'_>, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let len = values.len().max(1);
    let mut buf = budget.device::<f64>(0, len);
    let mut staged = budget.pinned::<f64>(0, len);
    staged[..values.len()].copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

fn download(budget: &Budget<'_>, stream: &Stream, buf: &Part<'_, f64>) -> Vec<f64> {
    let len = buf.len();
    let host = budget.pinned::<f64>(0, len.max(1));
    let host = stream.download(host, buf).unwrap().sync().unwrap();
    host[..len].to_vec()
}

fn ledger() -> Ledger {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Ledger::new(caps, Backing::Real, vec![0], false)
}

/// The shared fields, in this order, then each ordered pair's `RDMS`.
const SHARED: [&str; 7] = [
    "h1e",
    "h2e",
    "h1e_v_Sr",
    "h1e_v_Si",
    "h1e_v_Sir",
    "e_core",
    "e_virt",
];
const RDMS: [&str; 5] = ["dm1", "dm2", "dm3", "f3ca", "f3ac"];

/// A point: the shared fields, then each ordered pair `[I n + J]`'s five
/// RDMs, laid in `fields`; and B over every orbital, `[p][q][Q]`.
#[derive(Clone)]
struct Point {
    n: usize,
    fields: Vec<Vec<f64>>,
    b: Vec<f64>,
}

impl Point {
    /// `self + t d`.
    fn moved(&self, d: &Point, t: f64) -> Point {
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
    fn rdm(&self, i: usize, j: usize, k: usize) -> usize {
        SHARED.len() + (i * self.n + j) * RDMS.len() + k
    }
}

/// A case's mixed point and counts.
fn load(name: &str) -> (Counts, Point) {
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
/// its orbital pair (the module's "The points are moved off their symmetric
/// ones").
fn skew(p: &mut Point, c: &Counts) {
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
fn rotation(seed: u64, m: usize) -> Vec<f64> {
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
fn mix(p: &mut Point, c: &Counts) {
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
fn direction(seed: u64, at: &Point) -> Point {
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

/// The fixed random non-symmetric W̄ over `n` states.
fn w_bar(n: usize) -> Vec<f64> {
    fd::direction(TAKEN.seed, n * n)
}

/// `full`'s corner `[x0, x0 + nx) × [y0, y0 + ny)`, `[x][y][Q]`, or its
/// swap `[y][x][Q]`, over `n_mo` orbitals.
fn corner(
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
struct OnCard {
    blocks: MoBlocks<DeviceBuf<f64>>,
    /// h1e, h2e, the three `h1e_v` and δ.
    shared: Vec<DeviceBuf<f64>>,
    /// Each ordered pair's five RDMs.
    rdms: Vec<Vec<DeviceBuf<f64>>>,
    e_core: Vec<f64>,
    e_virt: Vec<f64>,
}

impl OnCard {
    fn new(budget: &Budget<'_>, stream: &Stream, c: &Counts, p: &Point) -> OnCard {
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

    fn inputs(&self, p: &Point, i: usize, j: usize) -> EnergyInputs<'_> {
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

    fn pairs(&self, p: &Point) -> Vec<EnergyInputs<'_>> {
        (0..p.n * p.n)
            .map(|k| self.inputs(p, k / p.n, k % p.n))
            .collect()
    }
}

/// `sc_effective_hamiltonian`'s n² elements at `p`, the whole extent.
fn forward(budget: &Budget<'_>, gpu: &GpuResources, c: &Counts, p: &Point) -> Vec<ClassEnergies> {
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
fn functional(elements: &[ClassEnergies], w: &[f64]) -> f64 {
    elements.iter().zip(w).map(|(e, w)| w * e.total).sum()
}

/// One state's twelve bar buffers, zeroed, each its field's length: h1e,
/// h2e, the three `h1e_v`, then the five RDMs'.
fn bar_buffers(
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
struct Bars {
    fields: Vec<Vec<f64>>,
    lambda: Vec<f64>,
}

/// `sc_effective_hamiltonian_adjoint` at `p` and `w`, or, at one state
/// and `one_root`, `class_energies_adjoint`: the elements and the bars.
fn adjoint(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    p: &Point,
    w: &[f64],
    one_root: bool,
) -> (Vec<ClassEnergies>, Bars) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let n = p.n;
    let mut sets: Vec<(Vec<DeviceBuf<f64>>, Vec<usize>)> =
        (0..n).map(|_| bar_buffers(budget, stream, p)).collect();
    let mut cores = vec![vec![0.0; c.core]; n];
    let mut virts = vec![vec![0.0; c.virt]; n];
    let mut lambda = upload(budget, stream, &vec![0.0; p.b.len()]);
    let (dev, pinned) = if one_root {
        class_energies_adjoint_scratch(c, Batch::Width(0))
    } else {
        sc_effective_hamiltonian_adjoint_scratch(c, Batch::Width(0))
    }
    .unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let mut handed: BTreeMap<(usize, usize), Vec<Vec<f64>>> = BTreeMap::new();
    let elements = {
        let mut bars: Vec<EnergyBars<'_>> = sets
            .iter_mut()
            .zip(cores.iter_mut().zip(virts.iter_mut()))
            .map(|((bufs, lens), (e_core, e_virt))| {
                let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] = &mut bufs[..] else {
                    unreachable!()
                };
                EnergyBars {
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
                    e_core,
                    e_virt,
                }
            })
            .collect();
        let len = p.b.len();
        let lambda = (&mut part_mut(&mut lambda, 0, len), 0);
        let pairs = card.pairs(p);
        if one_root {
            vec![
                class_energies_adjoint(
                    gpu,
                    c,
                    &card.blocks,
                    &pairs[0],
                    Batch::Width(0),
                    &mut bars[0],
                    lambda,
                    &mut host,
                    &mut work,
                )
                .unwrap(),
            ]
        } else {
            sc_effective_hamiltonian_adjoint(
                gpu,
                c,
                &card.blocks,
                &pairs,
                w,
                Batch::Width(0),
                &mut bars,
                lambda,
                |bra, ket, rdms| {
                    let got = rdms.iter().map(|r| download(budget, stream, r)).collect();
                    assert!(
                        handed.insert((bra, ket), got).is_none(),
                        "({bra}, {ket}) twice"
                    );
                    Ok(())
                },
                &mut host,
                &mut work,
            )
            .unwrap()
        }
    };
    let mut fields: Vec<Vec<f64>> = p.fields.iter().map(|f| vec![0.0; f.len()]).collect();
    let (shared, _) = &sets[0];
    for f in 0..5 {
        fields[f] = download(budget, stream, &part(&shared[f], 0, p.fields[f].len()));
    }
    fields[5] = cores[0].clone();
    fields[6] = virts[0].clone();
    for (j, (bufs, lens)) in sets.iter().enumerate() {
        for k in 0..RDMS.len() {
            fields[p.rdm(j, j, k)] = download(budget, stream, &part(&bufs[5 + k], 0, lens[5 + k]));
        }
    }
    assert_eq!(handed.len(), n * (n - 1), "every ordered pair handed once");
    for ((bra, ket), got) in handed {
        for (k, bar) in got.into_iter().enumerate() {
            fields[p.rdm(bra, ket, k)] = bar;
        }
    }
    let lambda = download(budget, stream, &part(&lambda, 0, p.b.len()));
    (elements, Bars { fields, lambda })
}

/// The products ⟨bar, direction⟩, field by field, then B's.
fn terms(bars: &Bars, d: &Point) -> Vec<f64> {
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

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_couplings_bars_match_the_difference_of_the_functional() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for name in CASES {
        let (c, at) = load(name);
        let w = w_bar(at.n);
        let reference = fd::read(TEST, &TAKEN, name);
        let (got, bars) = adjoint(&budget, &gpu, &c, &at, &w, false);
        let ahead = forward(&budget, &gpu, &c, &at);
        for (k, (g, f)) in got.iter().zip(&ahead).enumerate() {
            for (class, (x, y)) in g.classes.iter().zip(&f.classes).enumerate() {
                let (dn, de) = (x.norm - y.norm, x.energy - y.energy);
                assert!(
                    dn.abs() <= FORWARD && de.abs() <= FORWARD,
                    "{name} element {k} class {class}: {dn:e}, {de:e} off the forward's"
                );
            }
        }
        fd::guard(TEST, &reference, &[functional(&got, &w)], GUARD);
        for (u, &seed) in TAKEN.directions.iter().enumerate() {
            let t = terms(&bars, &direction(seed, &at));
            let sum: f64 = t.iter().sum();
            let largest = t.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            let diff = reference.difference[u][0];
            let off = (sum - diff).abs();
            eprintln!(
                "{name} direction {u}: ⟨bars, d⟩ {sum:.12e}, difference {diff:.12e}, off \
                 {off:.1e} of the largest term {largest:.1e}"
            );
            assert!(
                off <= DIFFERENCE * largest,
                "{name} along direction {u} is {off:e} off the difference, past {DIFFERENCE:e} \
                 of {largest:e}"
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_one_root_and_unit_weight_it_is_class_energies_adjoint() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(CASES[0]);
    for root in 0..at.n {
        // The root's own entry alone, as a one-state point.
        let mut fields = at.fields[..SHARED.len()].to_vec();
        fields.extend((0..RDMS.len()).map(|k| at.fields[at.rdm(root, root, k)].clone()));
        let one = Point {
            n: 1,
            fields,
            b: at.b.clone(),
        };
        let (got, bars) = adjoint(&budget, &gpu, &c, &one, &[1.0], false);
        let (want, wanted) = adjoint(&budget, &gpu, &c, &one, &[1.0], true);
        assert_eq!(got, want, "root {root}: the energies");
        let all = |b: &Bars| b.fields.concat().into_iter().chain(b.lambda.clone());
        let largest = all(&wanted).fold(0.0_f64, |m, x| m.max(x.abs()));
        let worst = all(&bars)
            .zip(all(&wanted))
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        eprintln!("root {root}: bars {worst:.1e} off class_energies_adjoint's, of {largest:.1e}");
        assert!(largest > 0.0, "root {root} has no bar");
        assert!(
            worst <= ONE_ROOT * largest,
            "root {root}: the bars are {worst:e} off class_energies_adjoint's"
        );
    }
}

/// The five-point differences of each case's L along `TAKEN`'s
/// directions, and L, its guard (`docs/testing.md`, "Finite-difference
/// references are generated, not recomputed").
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
    for name in CASES {
        let (c, at) = load(name);
        let w = w_bar(at.n);
        let l = |p: &Point| functional(&forward(&budget, &gpu, &c, p), &w);
        let difference = TAKEN
            .directions
            .iter()
            .map(|&seed| {
                let d = direction(seed, &at);
                let f: Vec<f64> = [-2.0, -1.0, 1.0, 2.0]
                    .iter()
                    .map(|t| l(&at.moved(&d, t * h)))
                    .collect();
                vec![(f[0] - 8.0 * f[1] + 8.0 * f[2] - f[3]) / (12.0 * h)]
            })
            .collect();
        cases.insert(
            name.to_owned(),
            fd::Case {
                value: vec![l(&at)],
                difference,
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}
