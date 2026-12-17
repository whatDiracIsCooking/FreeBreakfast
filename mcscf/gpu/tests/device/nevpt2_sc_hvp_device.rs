//! `fb_mcscf::nevpt2::sc_hvp`'s Hessian-vector product on GPU 0 (tier 4),
//! from `nevpt2/`'s golden inputs (`mcscf/gpu/tests/data/README.md`,
//! "`nevpt2/`") on N₂ cc-pVDZ:
//!
//! - **Each class against the difference of its bars**: the product along
//!   two random directions, each moving every field of `EnergyInputs` but δ
//!   and every element of B in the MO basis (the blocks the slabs read,
//!   B_vc as B_cv's corner), and Sijrs's also along the first's orbital
//!   energies alone and its B alone, so its analytic ε̇ part and its exact
//!   Ḃ part are each held on its own; contracted with a fixed random unit
//!   weight over every bar and Λ, against the committed five-point
//!   difference of `class_energy_adjoint`'s bars contracted with the same
//!   weight (`tests/data/nevpt2_sc_hvp_device_fd.json`, the generator
//!   below), within 1e-7 of the contraction's largest term, the
//!   field-by-field products. On the DF-CASSCF CAS(4,4), all-electron, with
//!   its correlated core and virtual orbitals mixed by
//!   `nevpt2_sc_adjoint_device.rs`'s fixed rotations (its golden point is
//!   symmetric, where SC is not differentiable in some perturbers: #3430):
//!   Sijrs, Sijr, Srsi, Srs and Sij, and Sr and Sir at a finer step. Si has
//!   no perturber past the energy's guard there, and a direction populates
//!   it at second order, the empty perturbers' rule (#3458), so Sr, Si and
//!   Sir are held again on the DF-RHF CAS(8,8), mixed the same way, where
//!   every perturber of every class is populated. Srs and Sij again on the
//!   DF-RHF CAS(4,4) with dm1 scaled to two active electrons and to two
//!   active holes, so each one-function class's η blocks are
//!   differentiated. The class energy and the contraction at the
//!   undisplaced inputs are the guard, within 1e-12; the product's returned
//!   energy is the forward's within 1e-13.
//! - **The step and the bar.** The bar is the difference's truncation `h⁴
//!   A⁽⁵⁾ / 30` and its rounding `~ ε |A| / h`, A the contraction, and each
//!   variant's step is where the generator's half-step ladder puts the
//!   first under the bar: h = 2⁻¹⁰ on the five classes and the scaled
//!   states (3.3e-9 of the largest term at worst, Sij at two active holes);
//!   h / 256 for Sr and Sir on the mixed CAS(4,4), whose slab rows of small
//!   norm put the bars' radius of convergence along the directions at a few
//!   1e-3 (Sr's ladder moved by units at h, and by 3.9e-9 at h / 256, 1.6e-8
//!   of its largest term); and h / 16 on CAS(8,8) (Sr's 1.1e-9 at h, 1.2e-7
//!   of its largest term, and 2.3e-12 at h / 16). Sijrs's bars are rational
//!   in the orbital energies, a D of order one, so its truncation along ε̇
//!   is of the same order.
//! - **The product is symmetric**: ⟨u, HVP v⟩ against ⟨v, HVP u⟩ over the
//!   two directions, each the pairing of the inputs' direction with the
//!   product's bars and of B's with Λ's, within 1e-10 of the largest term.
//! - **The whole walk**: `class_energies_hvp` over the eight classes on the
//!   mixed CAS(8,8), symmetric as each class is, within 1e-10 of the
//!   largest term; and ½ ⟨u, HVP u⟩ along each of the two directions
//!   against the committed nine-point second difference of the eight class
//!   energies' sum along it, halved, at k = `WALK` h = 2⁻⁹, within 1e-7 of
//!   the largest class energy (7.4e-9 hartree). Its truncation is `k⁸
//!   E⁽¹⁰⁾ / 3150`: the seven-point ladder's change falls as k⁶ from 2⁻⁷ to
//!   2⁻⁹ (1.2e-5 then 1.8e-7 along the first direction, 1.9e-5 then 3.6e-7
//!   along the second), the seven-point truncation at 2⁻⁹ about 5.7e-9 at
//!   worst, and the nine-point stencil takes that k⁶ term out; its rounding `~ 6.5 σ_E / k²`, σ_E the
//!   forward's rounding of the sum, is what the generator's ladder sees at k
//!   / 2, 1.7e-9 and 3.4e-9, so about a quarter of that at k. The mixed
//!   CAS(4,4) cannot hold it: Si's empty perturbers enter E's second order
//!   (#3458), and Sr's small-norm rows leave no step where both the
//!   truncation and the rounding of a second difference are under the bar.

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
    Batch, Class, ClassEnergies, ClassEnergy, EnergyInputs, class_energies, class_energies_scratch,
    class_energy, scratch,
};
use fb_mcscf::nevpt2::sc_adjoint::{EnergyBars, adjoint_scratch, class_energy_adjoint};
use fb_mcscf::nevpt2::sc_hvp::{
    class_energies_hvp, class_energies_hvp_scratch, class_energy_hvp, hvp_scratch,
};

const TEST: &str = "nevpt2_sc_hvp_device";
/// The step, the weight's seed and the directions' the reference was taken
/// at.
pub(crate) const TAKEN: fd::Taken = fd::Taken {
    h: 9.765_625e-4,
    seed: 3345,
    directions: [33_451, 33_452],
};
/// `nevpt2_sc_adjoint_device.rs`'s mixed variants' rotations.
const MIXED_SEEDS: [u64; 2] = [777, 778];
/// The whole walk's second difference is taken at `WALK` times `TAKEN.h`.
const WALK: f64 = 2.0;
/// The variant the whole walk is held on, and its key.
const WALK_ON: usize = 2;
const WALK_KEY: &str = "cas88_mixed/walk";
/// ½ ⟨u, HVP u⟩ against the second difference, relative to the largest
/// class energy.
const SECOND: f64 = 1e-7;
/// ⟨weight, product⟩ against the difference, relative to the largest term.
const DIFFERENCE: f64 = 1e-7;
/// ⟨u, HVP v⟩ against ⟨v, HVP u⟩, relative to the largest term.
const SYMMETRY: f64 = 1e-10;
/// The guard: the class energy and the contraction at the undisplaced
/// inputs.
const GUARD: f64 = 1e-12;
/// The product's returned energy against the forward's.
const ENERGY: f64 = 1e-13;

/// A variant: its key, its golden case, dm1's scale, whether its core and
/// virtual orbitals are mixed, its step as a multiple of `TAKEN.h`, and its
/// classes.
pub(crate) struct Variant {
    key: &'static str,
    case: &'static str,
    dm1: f64,
    mixed: bool,
    step: f64,
    classes: &'static [Class],
}

pub(crate) const VARIANTS: [Variant; 5] = [
    Variant {
        key: "cas44_casscf_mixed",
        case: "n2_ccpvdz_cas44_casscf_df",
        dm1: 1.0,
        mixed: true,
        step: 1.0,
        classes: &[
            Class::Sijrs,
            Class::Sijr,
            Class::Srsi,
            Class::Srs,
            Class::Sij,
        ],
    },
    // Sr's and Sir's slab rows of small norm: the bars' radius of
    // convergence along the directions is a few 1e-3, so their difference
    // is taken at h / 256 (the module's "The step and the bar"). Si has no
    // perturber past the guard here; a direction populates it at second
    // order, the empty perturbers' (#3458).
    Variant {
        key: "cas44_casscf_mixed_fine",
        case: "n2_ccpvdz_cas44_casscf_df",
        dm1: 1.0,
        mixed: true,
        step: 1.0 / 256.0,
        classes: &[Class::Sr, Class::Sir],
    },
    // Every perturber of every class populated and well conditioned: Si's
    // check, and the whole walk's.
    Variant {
        key: "cas88_mixed",
        case: "n2_ccpvdz_cas88_df",
        dm1: 1.0,
        mixed: true,
        step: 1.0 / 16.0,
        classes: &[Class::Sr, Class::Si, Class::Sir],
    },
    // dm1's trace 2: Srs is a one-function class.
    Variant {
        key: "cas44_two_electrons",
        case: "n2_ccpvdz_cas44_df",
        dm1: 0.5,
        mixed: false,
        step: 1.0,
        classes: &[Class::Srs],
    },
    // dm1's trace 6 of 8: Sij is.
    Variant {
        key: "cas44_two_holes",
        case: "n2_ccpvdz_cas44_df",
        dm1: 1.5,
        mixed: false,
        step: 1.0,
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
    let reversed: Vec<usize> = a.shape.iter().rev().copied().collect();
    let axes: Vec<usize> = (0..reversed.len()).rev().collect();
    (a.shape, permuted(&a.data, &reversed, &axes))
}

pub(crate) fn upload(budget: &Budget<'_>, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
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

pub(crate) fn ledger() -> Ledger {
    fb_core_gpu::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Ledger::new(caps, Backing::Real, vec![0], false)
}

/// The fields of `EnergyInputs` on the host, in this order; and B over
/// every orbital, `[p][q][Q]`, core, active, virtual.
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

/// A point of the inputs, or a direction or a bar of the same shape.
#[derive(Clone)]
pub(crate) struct Point {
    pub(crate) fields: Vec<Vec<f64>>,
    pub(crate) b: Vec<f64>,
}

impl Point {
    /// `self + t d`.
    pub(crate) fn moved(&self, d: &Point, t: f64) -> Point {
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

    /// The products ⟨self, other⟩, field by field, then B's.
    pub(crate) fn terms(&self, other: &Point) -> Vec<f64> {
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let mut out: Vec<f64> = self
            .fields
            .iter()
            .zip(&other.fields)
            .map(|(a, b)| dot(a, b))
            .collect();
        out.push(dot(&self.b, &other.b));
        out
    }
}

/// A variant's undisplaced point and counts, all-electron.
pub(crate) fn load(v: &Variant) -> (Counts, Point) {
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
    let mut at = Point { fields, b };
    if v.mixed {
        mix(&mut at, &counts);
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

/// `p` with its core and its virtual orbitals each mixed by a fixed random
/// rotation: B's core and virtual indices, `h1e_v_sr`'s rows, `h1e_v_si`'s
/// columns and `h1e_v_sir`'s both; the orbital energies kept.
fn mix(p: &mut Point, c: &Counts) {
    let (nc, n, nv, q) = (c.core, c.act, c.virt, c.aux);
    let n_mo = nc + n + nv;
    let (uc, uv) = (rotation(MIXED_SEEDS[0], nc), rotation(MIXED_SEEDS[1], nv));
    let mut u = vec![0.0; n_mo * n_mo];
    for k in 0..n_mo {
        u[k * n_mo + k] = 1.0;
    }
    for (at, m, r) in [(0, nc, &uc), (nc + n, nv, &uv)] {
        for x in 0..m {
            for y in 0..m {
                u[(at + x) * n_mo + at + y] = r[x * m + y];
            }
        }
    }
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

/// The unit vector of `seed` shaped as `at`: each field and B a unit
/// vector of its own.
pub(crate) fn direction(seed: u64, at: &Point) -> Point {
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

/// The directions `class` is held along at `at`: `TAKEN`'s two, and for
/// Sijrs the first's orbital energies alone and its B alone.
fn directions(class: Class, at: &Point) -> Vec<Point> {
    let mut out: Vec<Point> = TAKEN.directions.iter().map(|&s| direction(s, at)).collect();
    if class == Class::Sijrs {
        let d = &out[0];
        let zero = |x: &[f64]| vec![0.0; x.len()];
        let eps = Point {
            fields: (0..d.fields.len())
                .map(|k| {
                    if k >= 10 {
                        d.fields[k].clone()
                    } else {
                        zero(&d.fields[k])
                    }
                })
                .collect(),
            b: zero(&d.b),
        };
        let b = Point {
            fields: d.fields.iter().map(|f| zero(f)).collect(),
            b: d.b.clone(),
        };
        out.push(eps);
        out.push(b);
    }
    out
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

/// A point (or a direction) on GPU 0.
pub(crate) struct OnCard {
    pub(crate) blocks: MoBlocks<DeviceBuf<f64>>,
    /// The fields but the orbital energies, then δ.
    arrays: Vec<DeviceBuf<f64>>,
    e_core: Vec<f64>,
    e_virt: Vec<f64>,
}

impl OnCard {
    pub(crate) fn new(budget: &Budget<'_>, stream: &Stream, c: &Counts, p: &Point) -> OnCard {
        let (nc, n, nv) = (c.core, c.act, c.virt);
        let (a, v) = (nc, nc + n);
        let on = (c, v + nv);
        let up = |v: &[f64]| upload(budget, stream, v);
        let blocks = MoBlocks {
            aa: up(&corner(&p.b, on, (a, n), (a, n), false)),
            ca: up(&corner(&p.b, on, (0, nc), (a, n), false)),
            va: up(&corner(&p.b, on, (v, nv), (a, n), false)),
            cv: up(&corner(&p.b, on, (0, nc), (v, nv), false)),
            vc: up(&corner(&p.b, on, (0, nc), (v, nv), true)),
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

    pub(crate) fn inputs(&self, p: &Point) -> EnergyInputs<'_> {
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

/// Zeroed bars on the card shaped as `p`, `run` handed them as
/// `EnergyBars` and Λ, and their values brought back as a [`Point`] (Λ in
/// B's place).
pub(crate) fn with_bars<R>(
    budget: &Budget<'_>,
    stream: &Stream,
    p: &Point,
    run: impl FnOnce(&mut EnergyBars<'_>, &mut fb_core_gpu::device::PartMut<'_, f64>) -> R,
) -> (R, Point) {
    let lens: Vec<usize> = p.fields[..10].iter().map(Vec::len).collect();
    let mut bufs: Vec<DeviceBuf<f64>> = lens
        .iter()
        .map(|&l| upload(budget, stream, &vec![0.0; l]))
        .collect();
    let mut lambda = upload(budget, stream, &vec![0.0; p.b.len()]);
    let mut e_core = vec![0.0; p.fields[10].len()];
    let mut e_virt = vec![0.0; p.fields[11].len()];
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
        run(&mut bars, &mut part_mut(&mut lambda, 0, len))
    };
    let mut fields: Vec<Vec<f64>> = bufs
        .iter()
        .zip(&lens)
        .map(|(b, &l)| download(budget, stream, b, l))
        .collect();
    fields.push(e_core);
    fields.push(e_virt);
    let b = download(budget, stream, &lambda, p.b.len());
    (got, Point { fields, b })
}

/// `class_energy` of `class` at `p`, whole.
pub(crate) fn energy(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    class: Class,
    p: &Point,
) -> f64 {
    let card = OnCard::new(budget, gpu.stream(), c, p);
    let (dev, pinned) = scratch(class, c, Batch::Width(0)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let inputs = card.inputs(p);
    let got = class_energy(
        gpu,
        class,
        c,
        &card.blocks,
        &inputs,
        Batch::Width(0),
        &mut host,
        &mut work,
    )
    .unwrap();
    got.energy
}

/// The bars of `class` at `p` by `class_energy_adjoint`, and its energy.
fn adjoint(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    class: Class,
    p: &Point,
) -> (f64, Point) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let (dev, pinned) = adjoint_scratch(class, c, Batch::Width(0)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let inputs = card.inputs(p);
    let (got, bars) = with_bars(budget, stream, p, |bars, lambda| {
        class_energy_adjoint(
            gpu,
            class,
            c,
            &card.blocks,
            &inputs,
            Batch::Width(0),
            bars,
            (lambda, 0),
            &mut host,
            &mut work,
        )
        .unwrap()
    });
    (got.energy, bars)
}

/// The product of `class` at `p` along `d` at `batch`, and its returned
/// class energy.
pub(crate) fn hvp(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    class: Class,
    (p, d): (&Point, &Point),
    batch: Batch,
) -> (ClassEnergy, Point) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let dot = OnCard::new(budget, stream, c, d);
    let (dev, pinned) = hvp_scratch(class, c, batch).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let (inputs, dot_inputs) = (card.inputs(p), dot.inputs(d));
    with_bars(budget, stream, p, |bars, lambda| {
        class_energy_hvp(
            gpu,
            class,
            c,
            &card.blocks,
            &inputs,
            (&dot.blocks, &dot_inputs),
            batch,
            bars,
            (lambda, 0),
            &mut host,
            &mut work,
        )
        .unwrap()
    })
}

/// The eight classes' energies at `p` by `class_energies`.
pub(crate) fn energies(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    p: &Point,
) -> ClassEnergies {
    let card = OnCard::new(budget, gpu.stream(), c, p);
    let (dev, pinned) = class_energies_scratch(c, Batch::Width(0)).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let inputs = card.inputs(p);
    class_energies(
        gpu,
        c,
        &card.blocks,
        &inputs,
        Batch::Width(0),
        &mut host,
        &mut work,
    )
    .unwrap()
}

/// The whole walk's product at `p` along `d`, and its returned energies.
fn walk_hvp(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    c: &Counts,
    (p, d): (&Point, &Point),
) -> (ClassEnergies, Point) {
    let stream = gpu.stream();
    let card = OnCard::new(budget, stream, c, p);
    let dot = OnCard::new(budget, stream, c, d);
    let (dev, pinned) = class_energies_hvp_scratch(c, Batch::Budget).unwrap();
    let mut work = budget.device::<f64>(0, dev.max(1));
    let mut host = Some(budget.pinned::<f64>(0, pinned.max(1)));
    let (inputs, dot_inputs) = (card.inputs(p), dot.inputs(d));
    with_bars(budget, stream, p, |bars, lambda| {
        class_energies_hvp(
            gpu,
            c,
            &card.blocks,
            &inputs,
            (&dot.blocks, &dot_inputs),
            Batch::Budget,
            bars,
            (lambda, 0),
            &mut host,
            &mut work,
        )
        .unwrap()
    })
}

/// The largest class energy's size.
pub(crate) fn largest_class(e: &ClassEnergies) -> f64 {
    e.classes.iter().fold(0.0_f64, |m, x| m.max(x.energy.abs()))
}

/// The fixed random unit weight the bars are contracted with, shaped as
/// `at`.
fn weight(at: &Point) -> Point {
    let all = fd::direction(
        TAKEN.seed,
        at.fields.iter().map(Vec::len).sum::<usize>() + at.b.len(),
    );
    let mut rest = &all[..];
    let mut fields = Vec::new();
    for f in &at.fields {
        let (head, tail) = rest.split_at(f.len());
        fields.push(head.to_vec());
        rest = tail;
    }
    Point {
        fields,
        b: rest.to_vec(),
    }
}

fn key(v: &Variant, class: Class) -> String {
    format!("{}/{class:?}", v.key)
}

pub(crate) fn largest(terms: &[f64]) -> f64 {
    terms.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// Slow (#4148, #4103): `fb-steps`'
/// `the_sc_hessian_of_skew_formaldehyde_in_turned_coordinates_matches_the_reference`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_classs_product_matches_the_difference_of_its_bars() {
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
        let w = weight(&at);
        for &class in v.classes {
            let what = key(v, class);
            let reference = fd::read(TEST, &TAKEN, &what);
            let (e, bars) = adjoint(&budget, &gpu, &c, class, &at);
            let value: f64 = w.terms(&bars).iter().sum();
            fd::guard(TEST, &reference, &[e, value], GUARD);
            for (u, d) in directions(class, &at).iter().enumerate() {
                let (got, product) = hvp(&budget, &gpu, &c, class, (&at, d), Batch::Budget);
                let forward = energy(&budget, &gpu, &c, class, &at);
                assert!(
                    (got.energy - forward).abs() <= ENERGY,
                    "{what}: the product's energy {} is off the forward's {forward}",
                    got.energy
                );
                let terms = w.terms(&product);
                let sum: f64 = terms.iter().sum();
                let diff = reference.difference[u][0];
                let off = (sum - diff).abs();
                let big = largest(&terms);
                eprintln!(
                    "{what} direction {u}: ⟨w, HVP d⟩ {sum:.12e}, difference {diff:.12e}, off \
                     {off:.1e} of the largest term {big:.1e}"
                );
                assert!(
                    off <= DIFFERENCE * big,
                    "{what} along direction {u} is {off:e} off the difference, past \
                     {DIFFERENCE:e} of {big:e}"
                );
            }
            seen += 1;
        }
    }
    assert_eq!(seen, 12);
}

/// Slow (#4148, #4103): `fb-steps`'
/// `the_sc_hessian_of_skew_formaldehyde_in_turned_coordinates_matches_the_reference`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_classs_product_is_symmetric() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for v in &VARIANTS {
        let (c, at) = load(v);
        let [u, w] = TAKEN.directions.map(|s| direction(s, &at));
        for &class in v.classes {
            let (_, hu) = hvp(&budget, &gpu, &c, class, (&at, &u), Batch::Width(0));
            let (_, hw) = hvp(&budget, &gpu, &c, class, (&at, &w), Batch::Width(0));
            let (a, b) = (w.terms(&hu), u.terms(&hw));
            let (sa, sb): (f64, f64) = (a.iter().sum(), b.iter().sum());
            let big = largest(&a).max(largest(&b));
            eprintln!(
                "{} {class:?}: ⟨w, HVP u⟩ {sa:.15e}, ⟨u, HVP w⟩ {sb:.15e}, of the largest \
                 term {big:.1e}",
                v.key
            );
            assert!(
                (sa - sb).abs() <= SYMMETRY * big,
                "{} {class:?}'s product is {:e} off symmetric, past {SYMMETRY:e} of {big:e}",
                v.key,
                (sa - sb).abs()
            );
        }
    }
}

/// Slow (#4103): `fb-steps`'
/// `the_sc_hessian_of_skew_formaldehyde_in_turned_coordinates_matches_the_reference`,
/// whose chain walks the same SC product, is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_whole_walk_is_symmetric_and_matches_the_second_difference() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (c, at) = load(&VARIANTS[WALK_ON]);
    let reference = fd::read(TEST, &TAKEN, WALK_KEY);
    let forward = energies(&budget, &gpu, &c, &at);
    fd::guard(TEST, &reference, &[forward.total], GUARD);
    let scale = largest_class(&forward);
    let [u, w] = TAKEN.directions.map(|s| direction(s, &at));
    let (got, hu) = walk_hvp(&budget, &gpu, &c, (&at, &u));
    assert!(
        (got.total - forward.total).abs() <= ENERGY,
        "the walk's energy {} is off the forward's {}",
        got.total,
        forward.total
    );
    let (_, hw) = walk_hvp(&budget, &gpu, &c, (&at, &w));
    let (a, b) = (w.terms(&hu), u.terms(&hw));
    let (sa, sb): (f64, f64) = (a.iter().sum(), b.iter().sum());
    let big = largest(&a).max(largest(&b));
    eprintln!(
        "the walk: ⟨w, HVP u⟩ {sa:.15e}, ⟨u, HVP w⟩ {sb:.15e}, of the largest term {big:.1e}"
    );
    assert!(
        (sa - sb).abs() <= SYMMETRY * big,
        "the walk's product is {:e} off symmetric, past {SYMMETRY:e} of {big:e}",
        (sa - sb).abs()
    );
    for (k, (d, hd)) in [(&u, &hu), (&w, &hw)].into_iter().enumerate() {
        let half: f64 = 0.5 * d.terms(hd).iter().sum::<f64>();
        let diff = reference.difference[k][0];
        let off = (half - diff).abs();
        eprintln!(
            "the walk along direction {k}: ½ ⟨d, HVP d⟩ {half:.12e}, second difference \
             {diff:.12e}, off {off:.1e} of the largest class energy {scale:.1e}"
        );
        assert!(
            off <= SECOND * scale,
            "the walk along direction {k} is {off:e} off the second difference, past \
             {SECOND:e} of {scale:e}"
        );
    }
}

/// The five-point differences of each variant's class bars, contracted
/// with the fixed weight, along `TAKEN`'s directions, and the class energy
/// and the contraction there, its guard (`docs/testing.md`,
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
        let w = weight(&at);
        for &class in v.classes {
            let a = |p: &Point| -> f64 {
                w.terms(&adjoint(&budget, &gpu, &c, class, p).1)
                    .iter()
                    .sum()
            };
            let mut difference = Vec::new();
            for d in &directions(class, &at) {
                // The step and its half: the ladder's change is the
                // truncation's size, which the bar must clear.
                let at_step = |step: f64| -> f64 {
                    let f: Vec<f64> = [-2.0, -1.0, 1.0, 2.0]
                        .iter()
                        .map(|t| a(&at.moved(d, t * step)))
                        .collect();
                    (f[0] - 8.0 * f[1] + 8.0 * f[2] - f[3]) / (12.0 * step)
                };
                let step = h * v.step;
                let (one, half) = (at_step(step), at_step(step / 2.0));
                eprintln!(
                    "{} {class:?}: the difference {one:.12e}, at h / 2 {half:.12e}",
                    v.key
                );
                difference.push(vec![one]);
            }
            let (e, bars) = adjoint(&budget, &gpu, &c, class, &at);
            cases.insert(
                key(v, class),
                fd::Case {
                    value: vec![e, w.terms(&bars).iter().sum()],
                    difference,
                },
            );
        }
    }
    // The whole walk: ½ E'' of the eight classes' sum along each direction.
    let (c, at) = load(&VARIANTS[WALK_ON]);
    let total = |p: &Point| energies(&budget, &gpu, &c, p).total;
    let mut difference = Vec::new();
    for s in TAKEN.directions {
        let d = direction(s, &at);
        let at_step = |k: f64| -> f64 {
            let f: Vec<f64> = (-4..=4)
                .map(|t| total(&at.moved(&d, f64::from(t) * k)))
                .collect();
            let pair = |j: usize| f[4 - j] + f[4 + j];
            (-9.0 * pair(4) + 128.0 * pair(3) - 1008.0 * pair(2) + 8064.0 * pair(1)
                - 14350.0 * f[4])
                / (10080.0 * k * k)
        };
        let k = WALK * h;
        let (one, half) = (at_step(k), at_step(k / 2.0));
        eprintln!("the walk: the second difference {one:.12e}, at k / 2 {half:.12e}");
        difference.push(vec![one]);
    }
    cases.insert(
        WALK_KEY.to_owned(),
        fd::Case {
            value: vec![total(&at)],
            difference,
        },
    );
    fd::write(TEST, &TAKEN, &cases);
}
