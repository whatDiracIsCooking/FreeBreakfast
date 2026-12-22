//! `fb_mcscf::nevpt2::sc_adjoint`'s reverse on GPU 0 (tier 4), from
//! `nevpt2/`'s golden inputs (`mcscf/gpu/tests/data/README.md`,
//! "`nevpt2/`") on N₂ cc-pVDZ, the three cases that carry their 3-RDMs:
//!
//! - **The whole call's bars against the five-point difference of the SC
//!   correlation energy** along two random directions, each moving every
//!   field of `EnergyInputs` but δ and every element of B in the MO basis
//!   (the blocks the slabs read, B_vc as B_cv's corner): ⟨bars, direction⟩
//!   plus ⟨Λ, direction of B⟩ against the committed difference
//!   (`tests/data/nevpt2_sc_adjoint_device_fd.json`, the generator below)
//!   within 1e-7 of the largest of its terms, the field-by-field products.
//!   On CAS(8,8) over the DF-RHF orbitals, CAS(4,4) over them, and CAS(4,4)
//!   over the DF-CASSCF's with its lowest core orbital frozen: Λ over every
//!   orbital, the frozen one before the correlated frame, and the frozen
//!   column out of `h1e_v_si`, `h1e_v_sir` and the core energies. Its
//!   energies are `class_energies`' within 1e-13, the one code path forward,
//!   and the summed energy at the undisplaced inputs is the guard, within
//!   1e-12 of the stored one.
//! - **The two CAS(4,4) are mixed.** At their golden points Sr and Sir have
//!   perturbers in the metric's null space (D2h's π active space: a slab
//!   row the RDMs annihilate, N_k ~ 1e-8 by rounding), where `E_k = −N_k² /
//!   (Δ_k N_k + H_k)` is not differentiable: a random direction gives N_k and
//!   H_k each a first-order part, and the difference sees `−a² / (Δ a + b)`
//!   where the bars see nothing. So their correlated core and their virtual
//!   orbitals are each mixed by a fixed random rotation (B's indices, the
//!   `h1e_v`'s rows and columns; the orbital energies kept), which gives
//!   every perturber a slab row the metric does not annihilate. An adjoint
//!   check does not need the point to be a canonical one.
//! - **The step and the bar.** The bar is the difference's truncation `h⁴
//!   E⁽⁵⁾ / 30` and its rounding `~ ε |E| / h`. The truncation is largest on
//!   the mixed DF-CASSCF CAS(4,4), whose Sr keeps a perturber of small norm:
//!   measured 3.6e-3 at h = 1e-3, 1.0e-5 at 2.5e-4 and 3.1e-8 at 6.25e-5,
//!   falling as h⁴, so the step is 3.90625e-6, where it is about 1e-12 there.
//!   The rounding grows as 1/h, largest on CAS(8,8): 1.9e-10 at this step
//!   against a bar of 2e-9.
//! - **Each of Sijrs, Sijr, Srsi, Srs and Sij alone** the same way on
//!   CAS(4,4) and CAS(8,8) at their golden points, and Sr, Si and Sir on
//!   CAS(8,8). CAS(4,4) is run twice more with dm1 scaled to two active
//!   electrons (Srs) and to two active holes (Sij), so each one-function
//!   class's η is differentiated; an adjoint check does not need the scaled
//!   state to be physical.
//! - **Each of the eight classes in batches of three against itself
//!   whole**, on the mixed CAS(4,4) and CAS(8,8): every bar within
//!   `batched`'s bound of the largest bar, the tables' sums reassociated
//!   and carried through the finish; and the returned norm and
//!   energy against `class_energy`'s within 1e-13, its amplitudes within
//!   1e-10 (the forward's batched bars, `nevpt2_sc_device.rs`). CAS(4,4)'s Si
//!   has no perturber past the guard, and so no bar.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use crate::common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use common::fd;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{GpuResources, Stream, part, part_mut};
use fb_io::npy::read_npy;
use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
use fb_mcscf::nevpt2::sc::{
    Batch, Class, ClassEnergy, EnergyInputs, class_energies, class_energies_scratch, class_energy,
    scratch,
};
use fb_mcscf::nevpt2::sc_adjoint::{
    EnergyBars, adjoint_scratch, class_energies_adjoint, class_energies_adjoint_scratch,
    class_energy_adjoint,
};

const TEST: &str = "nevpt2_sc_adjoint_device";
/// The step, the data's seed (none) and the directions' the reference was
/// taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: 3.90625e-6,
    seed: 0,
    directions: [33_141, 33_142],
};
/// The seeds of a mixed variant's core and virtual rotations.
const MIXED_SEEDS: [u64; 2] = [777, 778];
/// ⟨bars, direction⟩ against the difference, relative to the largest term.
const DIFFERENCE: f64 = 1e-7;
/// The class energy at the undisplaced inputs against the stored one.
const GUARD: f64 = 1e-12;
/// The reverse's norm and energy against the forward's, in batches or
/// whole; the amplitudes.
const BATCHED: f64 = 1e-13;
const AMPLITUDES: f64 = 1e-10;

/// The classes each checked alone against its own difference on both
/// cases; Sr, Si and Sir on CAS(8,8) alone, since CAS(4,4)'s golden point
/// is not differentiable in them (the module's "The two CAS(4,4) are
/// mixed").
const CLASSES: [Class; 5] = [
    Class::Sijrs,
    Class::Sijr,
    Class::Srsi,
    Class::Srs,
    Class::Sij,
];

/// A variant: its key, its golden case, dm1's scale, whether its
/// correlated core and its virtual orbitals are mixed (the module's "The
/// two CAS(4,4) are mixed"), its core orbitals frozen (the lowest), and
/// its classes checked alone.
struct Variant {
    key: &'static str,
    case: &'static str,
    dm1: f64,
    mixed: bool,
    frozen: usize,
    classes: &'static [Class],
}

const VARIANTS: [Variant; 4] = [
    Variant {
        key: "cas44",
        case: "n2_ccpvdz_cas44_df",
        dm1: 1.0,
        mixed: false,
        frozen: 0,
        classes: &CLASSES,
    },
    Variant {
        key: "cas88",
        case: "n2_ccpvdz_cas88_df",
        dm1: 1.0,
        mixed: false,
        frozen: 0,
        classes: &Class::ALL,
    },
    // dm1's trace 2: Srs is a one-function class.
    Variant {
        key: "cas44_two_electrons",
        case: "n2_ccpvdz_cas44_df",
        dm1: 0.5,
        mixed: false,
        frozen: 0,
        classes: &[Class::Srs],
    },
    // dm1's trace 6 of 8: Sij is.
    Variant {
        key: "cas44_two_holes",
        case: "n2_ccpvdz_cas44_df",
        dm1: 1.5,
        mixed: false,
        frozen: 0,
        classes: &[Class::Sij],
    },
];

/// The variants the whole call is checked on: CAS(4,4) over the DF-RHF
/// orbitals, CAS(8,8), and CAS(4,4) over the DF-CASSCF's with its lowest
/// core orbital frozen, each CAS(4,4) off its symmetric point.
const WHOLE: [Variant; 3] = [
    Variant {
        key: "cas44_mixed",
        case: "n2_ccpvdz_cas44_df",
        dm1: 1.0,
        mixed: true,
        frozen: 0,
        classes: &[],
    },
    Variant {
        key: "cas88",
        case: "n2_ccpvdz_cas88_df",
        dm1: 1.0,
        mixed: false,
        frozen: 0,
        classes: &[],
    },
    Variant {
        key: "cas44_casscf_frozen_mixed",
        case: "n2_ccpvdz_cas44_casscf_df",
        dm1: 1.0,
        mixed: true,
        frozen: 1,
        classes: &[],
    },
];

/// The bars in batches of three against whole over `c`, relative to the
/// largest bar, by analysis; γ_K = K u / (1 − K u), u = 2⁻⁵³, bounds a sum
/// of K products' rounding, of their magnitudes, in any order, and a sum's
/// magnitudes are taken as the largest bar's.
///
/// A batch's tables are other gemm shapes than the whole walk's, so each
/// entry N_k and H_k sums its at most K = n_a⁶ products (Sr's and Si's dm3
/// terms, the deepest) in another order, and the two walks' within 2 γ_K of
/// the entry. That holds where no entry is a near-cancelling sum, which is
/// why CAS(4,4) is taken mixed (the module's "The two CAS(4,4) are mixed"):
/// at its golden point Sir's entries differ by 5e-11 of themselves. H/N
/// moves by 4 γ_K of itself, T = −1 / (Δ + H/N) by 4 γ_K ρ, ρ = (H/N) /
/// (Δ + H/N) ≤ 1 with Δ and H/N positive, so ∂E/∂H = T² by 8 γ_K and ∂E/∂N =
/// T (2 + ΔT) by 4 γ_K, ΔT in (−1, 0); the bars, linear in them, move by 8
/// γ_K. Their own sums take the walk's rows in another grouping, at most
/// n_c n_v (n_c + n_v) (Srsi's r, s, i and Sijr's r, j, i), then the
/// intermediates' adjoints, at most n_a⁵ deep (a16's onto h1e): within 2
/// γ_K' of each other, K' the two counts' sum.
fn batched(c: &Counts) -> f64 {
    let gamma = |k: usize| {
        let ku = k as f64 * f64::EPSILON / 2.0;
        ku / (1.0 - ku)
    };
    let (nc, n, nv) = (c.core, c.act, c.virt);
    8.0 * gamma(n.pow(6)) + 2.0 * gamma(nc * nv * (nc + nv) + n.pow(5))
}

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
    let f = v.frozen;
    let counts = Counts {
        aux: aa_shape[0],
        core: cv_shape[1] - f,
        act: aa_shape[1],
        virt: cv_shape[2],
    };
    let mut fields: Vec<Vec<f64>> = FIELDS.iter().map(|f| must(&dir, f).1).collect();
    for x in &mut fields[5] {
        *x *= v.dm1;
    }

    // The frozen core's columns out of h1e_v_si, h1e_v_sir and e_core.
    for k in [3, 4, 10] {
        let nc = cv_shape[1];
        fields[k] = fields[k]
            .chunks(nc)
            .flat_map(|row| row[f..].iter().copied())
            .collect();
    }
    // B over every orbital, the frozen core first: the golden blocks at
    // their corners, the rest (no class reads it) zero.
    let (nc, n, nv, q) = (counts.core + f, counts.act, counts.virt, counts.aux);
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
    let mut at = Point { fields, b };
    if v.mixed {
        mix(&mut at, &counts, f);
    }
    (counts, at)
}

/// A random orthogonal `n × n` matrix, row-major: `seed`'s rows by
/// Gram–Schmidt.
fn rotation(seed: u64, n: usize) -> Vec<f64> {
    let mut u = fd::direction(seed, n * n);
    for i in 0..n {
        for j in 0..i {
            let dot: f64 = (0..n).map(|k| u[i * n + k] * u[j * n + k]).sum();
            for k in 0..n {
                u[i * n + k] -= dot * u[j * n + k];
            }
        }
        let norm = (0..n).map(|k| u[i * n + k].powi(2)).sum::<f64>().sqrt();
        for k in 0..n {
            u[i * n + k] /= norm;
        }
    }
    u
}

/// `p` with its correlated core and its virtual orbitals each mixed by a
/// fixed random rotation (the module's "The two CAS(4,4) are mixed"): B's core and
/// virtual indices, `h1e_v_sr`'s rows, `h1e_v_si`'s columns and
/// `h1e_v_sir`'s both; the orbital energies kept.
fn mix(p: &mut Point, c: &Counts, frozen: usize) {
    let (nc, n, nv, q) = (c.core, c.act, c.virt, c.aux);
    let n_mo = frozen + nc + n + nv;
    let (uc, uv) = (rotation(MIXED_SEEDS[0], nc), rotation(MIXED_SEEDS[1], nv));
    // The whole rotation, the identity on the frozen and active orbitals.
    let mut u = vec![0.0; n_mo * n_mo];
    for k in 0..n_mo {
        u[k * n_mo + k] = 1.0;
    }
    for (at, m, r) in [(frozen, nc, &uc), (frozen + nc + n, nv, &uv)] {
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
        |a: &[f64], (rows, cols): (usize, usize), left: Option<&[f64]>, right: Option<&[f64]>| {
            let mut out = a.to_vec();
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
    p.fields[2] = turn(&p.fields[2], (nv, n), Some(&uv), None);
    p.fields[3] = turn(&p.fields[3], (n, nc), None, Some(&uc));
    p.fields[4] = turn(&p.fields[4], (nv, nc), Some(&uv), Some(&uc));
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
        let on = (c, v + nv);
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

/// `class_energy` of `class` at `p`, whole, or of each class by
/// `class_energies` when `class` is none.
fn energy(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, frozen): (&Counts, usize),
    class: Option<Class>,
    p: &Point,
) -> Vec<ClassEnergy> {
    let card = OnCard::new(budget, gpu.stream(), c, frozen, p);
    let (dev, pinned) = match class {
        Some(class) => scratch(class, c, Batch::Width(0)),
        None => class_energies_scratch(c, Batch::Width(0)),
    }
    .unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let (inputs, batch) = (card.inputs(p), Batch::Width(0));
    match class {
        Some(class) => vec![
            class_energy(
                gpu,
                class,
                c,
                &card.blocks,
                &inputs,
                batch,
                &mut host,
                &mut work,
            )
            .unwrap(),
        ],
        None => class_energies(gpu, c, &card.blocks, &inputs, batch, &mut host, &mut work)
            .unwrap()
            .classes
            .to_vec(),
    }
}

/// The reverse of `class` at `p` at `batch`, or the whole call's when
/// `class` is none: the forward's answer, a class each, and the bars,
/// each field's in `FIELDS`' order, then Λ over every orbital.
fn adjoint(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (c, frozen): (&Counts, usize),
    class: Option<Class>,
    p: &Point,
    batch: Batch,
) -> (Vec<ClassEnergy>, Vec<Vec<f64>>) {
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
    let (dev, pinned) = match class {
        Some(class) => adjoint_scratch(class, c, batch),
        None => class_energies_adjoint_scratch(c, batch),
    }
    .unwrap();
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
        let lambda = (&mut part_mut(&mut lambda, 0, len), frozen);
        let (inputs, blocks) = (card.inputs(p), &card.blocks);
        match class {
            Some(class) => vec![
                class_energy_adjoint(
                    gpu, class, c, blocks, &inputs, batch, &mut bars, lambda, &mut host, &mut work,
                )
                .unwrap(),
            ],
            None => class_energies_adjoint(
                gpu, c, blocks, &inputs, batch, &mut bars, lambda, &mut host, &mut work,
            )
            .unwrap()
            .classes
            .to_vec(),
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
    (got, out)
}

/// The summed energy of `classes`.
fn total(classes: &[ClassEnergy]) -> f64 {
    classes.iter().map(|c| c.energy).sum()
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

/// A reference's key: the variant's and the class's, `all` the whole
/// call's.
fn key(v: &Variant, class: Option<Class>) -> String {
    match class {
        Some(class) => format!("{}/{class:?}", v.key),
        None => format!("{}/all", v.key),
    }
}

/// `bars`' ⟨bars, d⟩ along each of `TAKEN`'s directions against
/// `reference`'s difference, within `DIFFERENCE` of the largest term.
fn check(what: &str, bars: &[Vec<f64>], at: &Point, reference: &fd::Case) {
    for (u, &seed) in TAKEN.directions.iter().enumerate() {
        let t = terms(bars, &direction(seed, at));
        let sum: f64 = t.iter().sum();
        let largest = t.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let diff = reference.difference[u][0];
        let off = (sum - diff).abs();
        eprintln!(
            "{what} direction {u}: ⟨bars, d⟩ {sum:.12e}, difference {diff:.12e}, off {off:.1e} \
             of the largest term {largest:.1e}"
        );
        assert!(
            off <= DIFFERENCE * largest,
            "{what} along direction {u} is {off:e} off the difference, past {DIFFERENCE:e} of \
             {largest:e}"
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_whole_calls_bars_match_the_difference_of_the_energy() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for v in &WHOLE {
        let (c, at) = load(v);
        let frame = (&c, v.frozen);
        let reference = fd::read(TEST, &TAKEN, &key(v, None));
        let (got, bars) = adjoint(&budget, &gpu, frame, None, &at, Batch::Width(0));
        let forward = energy(&budget, &gpu, frame, None, &at);
        for (class, (g, f)) in Class::ALL.iter().zip(got.iter().zip(&forward)) {
            let (dn, de) = (g.norm - f.norm, g.energy - f.energy);
            assert!(
                dn.abs() <= BATCHED && de.abs() <= BATCHED && g.amplitudes == f.amplitudes,
                "{} {class:?}: the whole call gives {dn:e}, {de:e} off class_energies'",
                v.key
            );
        }
        fd::guard(TEST, &reference, &[total(&got)], GUARD);
        check(&format!("{} whole", v.key), &bars, &at, &reference);
    }
}

/// Slow: `the_whole_calls_bars_match_the_difference_of_the_energy` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_classs_bars_match_the_difference_of_its_energy() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let mut seen = 0;
    for v in &VARIANTS {
        let (c, at) = load(v);
        for &class in v.classes {
            let reference = fd::read(TEST, &TAKEN, &key(v, Some(class)));
            let frame = (&c, v.frozen);
            let (got, bars) = adjoint(&budget, &gpu, frame, Some(class), &at, Batch::Width(0));
            fd::guard(TEST, &reference, &[total(&got)], GUARD);
            check(&format!("{} {class:?}", v.key), &bars, &at, &reference);
            seen += 1;
        }
    }
    assert_eq!(seen, CLASSES.len() + Class::ALL.len() + 2);
}

/// Slow: `the_whole_calls_bars_match_the_difference_of_the_energy` is its fast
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
    // CAS(4,4) mixed, as `batched` takes it, and CAS(8,8).
    for v in [&WHOLE[0], &VARIANTS[1]] {
        let (c, at) = load(v);
        let frame = (&c, v.frozen);
        let bar = batched(&c);
        for class in Class::ALL {
            let one = Some(class);
            let forward = &energy(&budget, &gpu, frame, one, &at)[0];
            let (whole, wb) = adjoint(&budget, &gpu, frame, one, &at, Batch::Width(0));
            let (three, tb) = adjoint(&budget, &gpu, frame, one, &at, Batch::Width(3));
            for got in [&whole[0], &three[0]] {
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
                "{} {class:?} in threes: bars {worst:.1e} off whole, of the largest {largest:.1e}, \
                 the bar {bar:.1e} of it",
                v.key
            );
            // CAS(4,4)'s Si has no perturber past the guard.
            let none = forward.amplitudes.iter().all(|&a| a == 0.0);
            assert!(largest > 0.0 || none, "{} {class:?} has no bar", v.key);
            assert!(
                worst <= bar * largest,
                "{} {class:?}'s bars in batches of three are {worst:e} off whole, past {bar:e} of \
                 {largest:e}",
                v.key
            );
        }
    }
}

/// The five-point differences of each variant's class energies, and of
/// each `WHOLE` variant's summed energy, along `TAKEN`'s directions, and
/// each energy, its guard (`docs/testing.md`,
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
    let jobs = VARIANTS
        .iter()
        .flat_map(|v| v.classes.iter().map(move |&class| (v, Some(class))))
        .chain(WHOLE.iter().map(|v| (v, None)));
    for (v, class) in jobs {
        let (c, at) = load(v);
        {
            let e = |p: &Point| total(&energy(&budget, &gpu, (&c, v.frozen), class, p));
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
