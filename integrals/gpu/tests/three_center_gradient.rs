//! `fb_integrals_sys::three_center_gradient_class`, the three-center
//! integrals' gradient `Σ Γ_mnP d(mn|P)/dR` (tier 4), on a skew water (no
//! symmetry to hide a sign) in cc-pVDZ / cc-pVDZ-JKFIT, and on a skew ZnH2
//! in cc-pVTZ / cc-pVTZ-acCD-6-6, whose ladder holds every class the
//! kernels have, the f classes and Zn's g orbital and l = 7, 8 aux ones
//! (it replaces the cc-pVTZ water, #2385), at a fixed random `Γ`,
//! spherical on all three indices.
//!
//! The finite-difference references are committed (`docs/testing.md`,
//! "Finite-difference references are generated, not recomputed"):
//! `tests/data/three_center_gradient_fd.json`, written by
//! `writes_the_difference_references` (`common::fd::command`). Each case:
//!
//! - The gradient along two seeded unit directions `v` over every atom,
//!   `g · v`, against the committed fourth-order central difference
//!   (h = 1e-4 bohr) of the device's own spherical (mn|P),
//!   `three_center_spherical_class`'s, contracted with the same `Γ` on the
//!   host, `(8 (f(h v) - f(-h v)) - (f(2h v) - f(-2h v))) / 12h`. The bar is
//!   1e-7 hartree/bohr, the second-order difference's truncation `h² f‴ / 6`
//!   at an O(10) third derivative along a unit direction. A random `Γ` of
//!   O(1) entries has a far larger one in cc-pVTZ, about 500, so the bar
//!   holds the fourth-order difference, whose truncation `h⁴ f⁽⁵⁾ / 30` is
//!   far below it, as is its rounding, about `ε |f| / h`, and the analytic
//!   side's. Taken at #2385: 6.3e-9 (water), 6.2e-9 (ZnH2).
//! - Its sum over the atoms, per axis. No centre of (mn|P) is inferred
//!   from the others (`docs/gradient.md`, "Which centre is derived"), so the
//!   sum is zero only to the kernel's error in each integral and the
//!   rounding of its atomic adds: a few `ε` of the largest term it cancels,
//!   with `√N` growth over the `N = n_ao² n_aux` products of a component.
//!   That term `t` is read off the one launch, which sends each centre's
//!   terms to an atom of its own (the bra's at `A`, the ket's at
//!   `n_atom + A`, the aux shell's at `2 n_atom + A`), the gradient their
//!   sum per atom. The bar is
//!   `4 ε √N t`, one formula for both cases, printed with the sum in units
//!   of `ε √N t`: water 0.13 (1.3e-13), ZnH2 2.17, Zn's tight primitives
//!   cancelling inside each integral (the f classes as much as the g
//!   ones), passing with a factor of 1.8.
//! - The guard: the contracted (mn|P) at the undisplaced geometry against
//!   the committed one. The two are one sum of `N` products on another run
//!   or card, so they differ by the kernels' rounding, a few `ε` of the
//!   largest product `p` with `√N` growth: the bar is `16 ε √N p`,
//!   `three_center_derivative.rs`'s formula. A change to the integrals
//!   that moves the difference past its bar moves this by more, and fails
//!   naming the command that writes the reference again.
//!
//! The gradient's cells are cut toward the kernel's target as the steps
//! cut them (`common/cut.rs`). The ZnH2 case is a slow case
//! (`docs/testing.md`, "Slow cases"), 31 s in release on the RTX 3080,
//! most of it the guard's (mn|P) contracted on the host; the water's,
//! 0.6 s, is its family's representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own ledger and host arrays, outside any step's run; it reads its result back, the harness waits"
)]

mod common;

use common::{cut, fd};
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::types::Double3;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, Plain};
use fb_core_gpu::device::{DeviceSlice, Stream};
use fb_integrals::df_eri::for_each_pair;
use fb_integrals_sys::{
    FB_THREE_CENTER_AUX_FIELDS, FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM,
    FB_THREE_CENTER_GRADIENT_CELL_FIELDS, FB_THREE_CENTER_GRADIENT_CELL_TARGET,
    FB_THREE_CENTER_PACKED_CELL_FIELDS, RECORD_F64_FIELDS, RECORD_I32_FIELDS, ao_offset_at, bra_at,
    centre_at, check_library, ket_at, mmd_records, rank_at, rec_begin_at, shells_len, tables_len,
    three_center_gradient_class, three_center_spherical_class,
};

/// The step of the central difference, bohr.
const H: f64 = 1e-4;
/// The bar against the difference, hartree/bohr.
const BAR: f64 = 1e-7;
/// The bar on the sum over the atoms, in `ε √N` of the largest centre's
/// term (module docs).
const SUM_FACTOR: f64 = 4.0;
/// The seed of `Γ`.
const SEED: u64 = 0x2099;
/// The seeds of the two directions the difference is taken along.
const DIRECTIONS: [u64; 2] = [0x2385_0003, 0x2385_0004];
/// The guard's bar, in `ε √N` of the contracted value's largest product
/// (module docs).
const GUARD_FACTOR: f64 = 16.0;

const AUX_FIELDS: usize = FB_THREE_CENTER_AUX_FIELDS as usize;
const ENERGY_CELL_FIELDS: usize = FB_THREE_CENTER_PACKED_CELL_FIELDS as usize;
const GRADIENT_CELL_FIELDS: usize = FB_THREE_CENTER_GRADIENT_CELL_FIELDS as usize;

/// Whether the gates' fast mode is on: `FREE_BREAKFAST_FAST_TESTS` set,
/// non-empty and not starting with `0` (`docs/testing.md`, "Slow cases").
fn fast_tests() -> bool {
    std::env::var("FREE_BREAKFAST_FAST_TESTS").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
}

/// A water with no symmetry, bohr: `fb-integrals-host`'s gradients' own.
fn water() -> Molecule {
    let m = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0 1\nH 0 1 0\n", 0, 1).expect("an XYZ");
    moved(
        &m,
        &[[0.0, 0.0, 0.0], [1.43, 0.21, -1.07], [-1.38, 0.35, -1.12]],
    )
}

/// A zinc dihydride with no symmetry, bohr: the water's frame stretched to
/// Zn–H bonds of about 2.9 bohr. Zn's cc-pVTZ shells reach g and its
/// cc-pVTZ-acCD-6-6 shells l = 8, the derivative kernels' top classes.
fn zinc_hydride() -> Molecule {
    let m = fb_io::xyz::parse_xyz("3\n\nZn 0 0 0\nH 0 0 1\nH 0 1 0\n", 0, 1).expect("an XYZ");
    moved(
        &m,
        &[[0.0, 0.0, 0.0], [2.29, 0.34, -1.71], [-2.21, 0.56, -1.79]],
    )
}

/// `m` with its atoms at `at`, bohr.
fn moved(m: &Molecule, at: &[[f64; 3]]) -> Molecule {
    let atoms = m
        .atoms()
        .iter()
        .zip(at)
        .map(|(atom, p)| {
            let mut atom = *atom;
            atom.position = Double3 {
                x: p[0],
                y: p[1],
                z: p[2],
            };
            atom
        })
        .collect();
    Molecule::new(atoms, m.charge(), m.multiplicity())
}

/// The orbital and aux sets `names` on `m`, primitive-normalized as the
/// steps place them.
fn bases(m: &Molecule, (orbital, aux): (&str, &str)) -> (BasisSet, BasisSet) {
    let orbital = fb_io::basis::resolve_basis(orbital)
        .expect("a carried basis")
        .primitive_normalized()
        .place(m)
        .expect("the basis covers the molecule");
    let aux = fb_io::basis::resolve_aux_basis(aux)
        .expect("a carried aux basis")
        .primitive_normalized()
        .place(m)
        .expect("the aux basis covers the molecule");
    (orbital, aux)
}

/// Each shell's atom.
fn shell_atoms(basis: &BasisSet) -> Vec<i32> {
    let mut atom_of = vec![0; basis.nshells() as usize];
    for a in 0..basis.natoms() {
        let first = basis.atom_shell_offset(a) as usize;
        let count = basis.atom_shell_count(a) as usize;
        atom_of[first..first + count].fill(a as i32);
    }
    atom_of
}

/// A real ledger on device 0, for the buffers.
fn ledger() -> Ledger {
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Ledger::new(caps, Backing::Real, vec![0], false)
}

/// `data` uploaded into a device buffer.
fn device<T: Plain>(budget: &Budget<'_>, stream: &Stream, data: &[T]) -> DeviceBuf<T> {
    let mut host = budget.pinned::<T>(0, data.len());
    host.copy_from_slice(data);
    let mut d = budget.device::<T>(0, data.len());
    drop(stream.upload(&mut d, host).unwrap().sync().unwrap());
    d
}

/// One shell pair of a class: its record range, its shells' first
/// spherical functions, their atoms, whether it is a shell with itself,
/// and its first column in the packed (mn|P).
struct Pair {
    rec: (i32, i32),
    off: (i32, i32),
    atom: (i32, i32),
    diagonal: bool,
    col: usize,
}

/// One class `(la, lb)`: its record count, its records on the device and
/// its pairs.
struct Class {
    l: (i32, i32),
    n_rec: usize,
    records: DeviceBuf<f64>,
    pairs: Vec<Pair>,
}

/// One aux shell: its record range, its first spherical function, its
/// atom and its momentum.
struct AuxShell {
    rec: (i32, i32),
    off: i32,
    atom: i32,
    l: i32,
}

/// One geometry's records on the device and its cells' fields on the host.
struct Geometry {
    n_ao: usize,
    n_aux: usize,
    n_atom: usize,
    n_col: usize,
    classes: Vec<Class>,
    n_aux_rec: usize,
    aux: DeviceBuf<f64>,
    aux_shells: Vec<AuxShell>,
}

impl Geometry {
    fn new(budget: &Budget<'_>, stream: &Stream, m: &Molecule, names: (&str, &str)) -> Self {
        let (basis, aux) = bases(m, names);
        let shells = basis.shells();
        let n_shell = shells.len();
        let n_prim: usize = shells.iter().map(|s| s.nprimitives() as usize).sum();

        let mut h_shells = vec![0.0; shells_len(n_shell, n_prim)];
        let mut prim = 0;
        for (s, shell) in shells.iter().enumerate() {
            for p in shell.primitives() {
                h_shells[prim] = p.exponent;
                h_shells[n_prim + prim] = p.coefficient;
                prim += 1;
            }
            let c = shell.center();
            for (axis, x) in [c.x, c.y, c.z].into_iter().enumerate() {
                h_shells[centre_at(n_shell, n_prim, axis) + s] = x;
            }
        }
        let d_shells = device(budget, stream, &h_shells);

        let mut ls: Vec<(i32, i32)> = Vec::new();
        let mut by_class: Vec<Vec<(u32, u32)>> = Vec::new();
        for_each_pair(&basis, |la, lb, bra, ket| {
            match ls.iter().position(|&c| c == (la, lb)) {
                Some(c) => by_class[c].push((bra, ket)),
                None => {
                    ls.push((la, lb));
                    by_class.push(vec![(bra, ket)]);
                }
            }
        });
        let mut rank = vec![0; n_shell];
        let mut rank_of_l = [0i32; 8];
        for (s, shell) in shells.iter().enumerate() {
            let l = shell.angular_momentum() as usize;
            rank[s] = rank_of_l[l];
            rank_of_l[l] += 1;
        }
        let atom_of = shell_atoms(&basis);
        let sph = |l: i32| (2 * l + 1) as usize;

        let mut classes = Vec::new();
        let mut col = 0;
        for ((la, lb), class_pairs) in ls.into_iter().zip(by_class) {
            let n_pairs = class_pairs.len();
            let mut t = vec![0; tables_len(n_shell, n_pairs)];
            let mut p = 0;
            for (s, shell) in shells.iter().enumerate() {
                p += shell.nprimitives() as i32;
                t[s + 1] = p;
                t[ao_offset_at(n_shell) + s] = basis.ao_offset_cart(s as u32) as i32;
                t[rank_at(n_shell) + s] = rank[s];
            }
            let mut pairs = Vec::new();
            let mut rec = 0;
            for (k, &(bra, ket)) in class_pairs.iter().enumerate() {
                let n = (shells[bra as usize].nprimitives() * shells[ket as usize].nprimitives())
                    as i32;
                t[rec_begin_at(n_shell) + k + 1] = rec + n;
                t[bra_at(n_shell, n_pairs) + k] = bra as i32;
                t[ket_at(n_shell, n_pairs) + k] = ket as i32;
                pairs.push(Pair {
                    rec: (rec, rec + n),
                    off: (
                        basis.ao_offset_sphe(bra) as i32,
                        basis.ao_offset_sphe(ket) as i32,
                    ),
                    atom: (atom_of[bra as usize], atom_of[ket as usize]),
                    diagonal: bra == ket,
                    col,
                });
                col += sph(la) * sph(lb);
                rec += n;
            }
            let n_rec = rec as usize;
            let mut h_t = budget.pinned::<i32>(0, t.len());
            h_t.copy_from_slice(&t);
            let mut t_dev = budget.device::<i32>(0, t.len());
            let mut f64s = budget.device::<f64>(0, RECORD_F64_FIELDS * n_rec);
            let mut i32s = budget.device::<i32>(0, RECORD_I32_FIELDS * n_rec);
            drop(
                mmd_records(
                    stream,
                    (n_shell, n_prim),
                    &d_shells,
                    (n_pairs, n_rec),
                    h_t,
                    &mut t_dev,
                    &mut f64s,
                    &mut i32s,
                )
                .expect("the records")
                .sync()
                .unwrap(),
            );
            classes.push(Class {
                l: (la, lb),
                n_rec,
                records: f64s,
                pairs,
            });
        }

        let n_aux_rec: usize = aux.shells().iter().map(|s| s.nprimitives() as usize).sum();
        let mut h_aux = vec![0.0; AUX_FIELDS * n_aux_rec];
        let aux_atom = shell_atoms(&aux);
        let mut aux_shells = Vec::new();
        let mut r = 0;
        for (s, shell) in aux.shells().iter().enumerate() {
            let c = shell.center();
            let first = r as i32;
            for p in shell.primitives() {
                let weight = p.coefficient * (std::f64::consts::PI / p.exponent).powf(1.5);
                for (f, v) in [c.x, c.y, c.z, p.exponent, weight].into_iter().enumerate() {
                    h_aux[f * n_aux_rec + r] = v;
                }
                r += 1;
            }
            aux_shells.push(AuxShell {
                rec: (first, r as i32),
                off: aux.ao_offset_sphe(s as u32) as i32,
                atom: aux_atom[s],
                l: shell.angular_momentum(),
            });
        }
        Geometry {
            n_ao: basis.nao_sphe() as usize,
            n_aux: aux.nao_sphe() as usize,
            n_atom: basis.natoms() as usize,
            n_col: col,
            classes,
            n_aux_rec,
            aux: device(budget, stream, &h_aux),
            aux_shells,
        }
    }

    /// The aux shells of momentum `lp`.
    fn of_l(&self, lp: i32) -> Vec<&AuxShell> {
        self.aux_shells.iter().filter(|s| s.l == lp).collect()
    }

    /// The whole spherical (mn|P) through `three_center_spherical_class`,
    /// packed: each pair's block from its column, aux fastest.
    fn eri3(&self, budget: &Budget<'_>, stream: &Stream) -> Vec<f64> {
        let mut eri3 = budget.device::<f64>(0, self.n_col * self.n_aux);
        stream.zero(&mut eri3).unwrap();
        for Class {
            l: (la, lb),
            n_rec,
            records,
            pairs,
        } in &self.classes
        {
            for lp in 0..=FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM {
                let shells = self.of_l(lp);
                if shells.is_empty() {
                    continue;
                }
                let n_cell = pairs.len() * shells.len();
                let mut cells = vec![0; ENERGY_CELL_FIELDS * n_cell];
                for (k, (pair, shell)) in pairs
                    .iter()
                    .flat_map(|p| shells.iter().map(move |s| (p, s)))
                    .enumerate()
                {
                    let dst = pair.col * self.n_aux + shell.off as usize;
                    let fields = [
                        pair.rec.0,
                        pair.rec.1,
                        shell.rec.0,
                        shell.rec.1,
                        dst as i32,
                        i32::from(pair.diagonal),
                    ];
                    for (f, v) in fields.into_iter().enumerate() {
                        cells[f * n_cell + k] = v;
                    }
                }
                let mut h_cells = budget.pinned::<i32>(0, cells.len());
                h_cells.copy_from_slice(&cells);
                let mut d_cells = budget.device::<i32>(0, cells.len());
                drop(
                    three_center_spherical_class(
                        stream,
                        (*la, *lb, lp),
                        *n_rec,
                        records,
                        self.n_aux_rec,
                        &self.aux,
                        n_cell,
                        h_cells,
                        &mut d_cells,
                        (self.n_col, self.n_aux),
                        &mut eri3,
                    )
                    .expect("the (mn|P) launch")
                    .sync()
                    .unwrap(),
                );
            }
        }
        let host = budget.pinned::<f64>(0, eri3.len());
        stream
            .download(host, &eri3)
            .unwrap()
            .sync()
            .unwrap()
            .to_vec()
    }

    /// `Σ_mnP Γ_mnP (mn|P)` over the device's packed (mn|P), on the host, and
    /// the largest of its products.
    fn contracted(&self, budget: &Budget<'_>, stream: &Stream, gamma: &[f64]) -> (f64, f64) {
        let eri3 = self.eri3(budget, stream);
        let (n_ao, n_aux) = (self.n_ao, self.n_aux);
        let at = |m: usize, n: usize, p: usize| gamma[(m * n_ao + n) * n_aux + p];
        let (mut sum, mut largest) = (0.0, 0.0_f64);
        for Class {
            l: (la, lb), pairs, ..
        } in &self.classes
        {
            let (na, nb) = ((2 * la + 1) as usize, (2 * lb + 1) as usize);
            for pair in pairs {
                let (oa, ob) = (pair.off.0 as usize, pair.off.1 as usize);
                for mu in 0..na {
                    for nu in 0..nb {
                        let row = &eri3[(pair.col + mu * nb + nu) * n_aux..][..n_aux];
                        for (p, x) in row.iter().enumerate() {
                            let w = if pair.diagonal {
                                at(oa + mu, oa + nu, p)
                            } else {
                                at(oa + mu, ob + nu, p) + at(ob + nu, oa + mu, p)
                            };
                            sum += w * x;
                            largest = largest.max((w * x).abs());
                        }
                    }
                }
            }
        }
        (sum, largest)
    }

    /// `Σ_mnP Γ_mnP d(mn|P)/dR`, `n_atom × 3`, through
    /// `three_center_gradient_class`, one launch per class; with `split`,
    /// `3 n_atom × 3`, each centre's terms apart: the bra's at atom `A`,
    /// the ket's at `n_atom + A`, the aux shell's at `2 n_atom + A`.
    fn gradient(
        &self,
        budget: &Budget<'_>,
        stream: &Stream,
        gamma: &[f64],
        split: bool,
    ) -> Vec<f64> {
        let d_gamma = device(budget, stream, gamma);
        let (roles, step) = if split {
            (3, self.n_atom as i32)
        } else {
            (1, 0)
        };
        let mut g = budget.device::<f64>(0, 3 * roles * self.n_atom);
        stream.zero(&mut g).unwrap();
        for Class {
            l: (la, lb),
            n_rec,
            records,
            pairs,
        } in &self.classes
        {
            for lp in 0..=FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM {
                let shells = self.of_l(lp);
                if shells.is_empty() {
                    continue;
                }
                // Cut toward the kernel's target as the steps cut them.
                let whole: Vec<(&Pair, &AuxShell)> = pairs
                    .iter()
                    .flat_map(|p| shells.iter().map(move |s| (p, *s)))
                    .collect();
                let ranges: Vec<_> = whole.iter().map(|(p, s)| (p.rec, s.rec)).collect();
                let subs = cut::cut(&ranges, FB_THREE_CENTER_GRADIENT_CELL_TARGET);
                let n_cell = subs.len();
                let mut cells = vec![0; GRADIENT_CELL_FIELDS * n_cell];
                for (k, (c, bra, aux)) in subs.into_iter().enumerate() {
                    let (pair, shell) = whole[c];
                    let fields = [
                        bra.0,
                        bra.1,
                        aux.0,
                        aux.1,
                        pair.off.0,
                        pair.off.1,
                        shell.off,
                        pair.atom.0,
                        pair.atom.1 + step,
                        shell.atom + 2 * step,
                    ];
                    for (f, v) in fields.into_iter().enumerate() {
                        cells[f * n_cell + k] = v;
                    }
                }
                let mut h_cells = budget.pinned::<i32>(0, cells.len());
                h_cells.copy_from_slice(&cells);
                let mut d_cells = budget.device::<i32>(0, cells.len());
                drop(
                    three_center_gradient_class(
                        stream,
                        (*la, *lb, lp),
                        *n_rec,
                        records,
                        self.n_aux_rec,
                        &self.aux,
                        n_cell,
                        h_cells,
                        &mut d_cells,
                        (self.n_ao, self.n_aux, roles * self.n_atom, 1),
                        &d_gamma,
                        &mut g,
                    )
                    .expect("the gradient launch")
                    .sync()
                    .unwrap(),
                );
            }
        }
        let host = budget.pinned::<f64>(0, g.len());
        stream.download(host, &g).unwrap().sync().unwrap().to_vec()
    }
}

/// `Γ`, `n_ao × n_ao × n_aux` uniform in [-1, 1) from [`SEED`], with no
/// symmetry in `(m, n)`.
fn gamma(len: usize) -> Vec<f64> {
    uniform(SEED, len)
}

/// A unit direction over the `n` nuclear coordinates, uniform in [-1, 1)
/// from `seed` before it is scaled: every atom moves, along a skew axis.
fn direction(seed: u64, n: usize) -> Vec<f64> {
    let v = uniform(seed, n);
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.into_iter().map(|x| x / norm).collect()
}

/// `len` numbers uniform in [-1, 1) from `seed` (splitmix64).
fn uniform(seed: u64, len: usize) -> Vec<f64> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            2.0 * ((z >> 11) as f64 / (1u64 << 53) as f64) - 1.0
        })
        .collect()
}

/// This file's finite-difference reference (`tests/data/`).
const TEST: &str = "three_center_gradient";
/// What the reference was taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: H,
    seed: SEED,
    directions: DIRECTIONS,
};

/// The cases, each a key into the reference, its molecule and its sets.
type Case = (&'static str, fn() -> Molecule, (&'static str, &'static str));
const CASES: [Case; 2] = [
    ("water", water, ("cc-pvdz", "cc-pvdz-jkfit")),
    ("znh2", zinc_hydride, ("cc-pvtz", "cc-pvtz-accd-6-6")),
];

/// `label`'s case.
fn case(label: &str) -> Case {
    *CASES.iter().find(|c| c.0 == label).expect("a case")
}

/// A case's key in the reference: its label and sets.
fn key((label, _, names): Case) -> String {
    format!("{label}/{}/{}", names.0, names.1)
}

/// The atoms of `m` moved by `by` along `v`, bohr.
fn displaced(m: &Molecule, by: f64, v: &[f64]) -> Molecule {
    let at: Vec<[f64; 3]> = m
        .atoms()
        .iter()
        .enumerate()
        .map(|(a, atom)| {
            let p = [atom.position.x, atom.position.y, atom.position.z];
            std::array::from_fn(|k| p[k] + by * v[3 * a + k])
        })
        .collect();
    moved(m, &at)
}

/// The analytic gradient along each direction against the committed
/// difference, its sum over the atoms, and the guard, for `label`'s case.
fn check(label: &str) {
    check_library().expect("the library is the bindings'");
    let case = case(label);
    let (_, molecule, names) = case;
    let reference = fd::read(TEST, &TAKEN, &key(case));
    let ledger = ledger();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let m = molecule();
    let here = Geometry::new(&budget, &stream, &m, names);
    let gamma = gamma(here.n_ao * here.n_ao * here.n_aux);
    let terms = (here.n_ao * here.n_ao * here.n_aux) as f64;

    let (value, product) = here.contracted(&budget, &stream, &gamma);
    let moved_by = (value - reference.value[0]).abs();
    let guard = GUARD_FACTOR * f64::EPSILON * terms.sqrt() * product;
    assert!(
        moved_by <= guard,
        "the contracted (mn|P) moved by {moved_by:e} (bar {guard:e}) since the reference \
         was taken: write it again with `{}`",
        fd::command(TEST)
    );

    // One launch a class, each centre's terms apart; the gradient is their
    // sum per atom.
    let centres = here.gradient(&budget, &stream, &gamma, true);
    let n = 3 * here.n_atom;
    let got: Vec<f64> = (0..n)
        .map(|x| (0..3).map(|r| centres[r * n + x]).sum())
        .collect();
    let mut worst = 0.0_f64;
    for (seed, want) in DIRECTIONS.iter().zip(&reference.difference) {
        let v = direction(*seed, got.len());
        let gv: f64 = got.iter().zip(&v).map(|(g, x)| g * x).sum();
        worst = worst.max((gv - want[0]).abs());
    }
    let largest = got.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let sums: Vec<f64> = (0..3)
        .map(|k| got.iter().skip(k).step_by(3).sum())
        .collect();
    let largest_sum = sums.iter().fold(0.0_f64, |m, s| m.max(s.abs()));
    let scale = centres.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let unit = f64::EPSILON * terms.sqrt() * scale;
    println!(
        "{label} {} / {}: seed {SEED:#x}, directions {DIRECTIONS:#x?}, guard moved \
         {moved_by:.2e} of {guard:.2e}, max |g| = {largest:.3e}, max |g · v - difference| = \
         {worst:.2e}, Σ_A per axis = {sums:?}, largest centre's term {scale:.3e}, ε √N of it \
         {unit:.2e}, the sum in it {:.2}",
        names.0,
        names.1,
        largest_sum / unit
    );
    assert!(largest > 1e-2, "the gradient is not empty: {got:?}");
    assert!(
        worst <= BAR,
        "g · v misses the difference by {worst:e}: {got:?}"
    );
    assert!(
        largest_sum <= SUM_FACTOR * unit,
        "the atoms sum to {sums:?}"
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn matches_the_difference_and_sums_to_zero_in_cc_pvdz() {
    check("water");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn matches_the_difference_and_sums_to_zero_at_g_and_l_8() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check("znh2");
}

/// The generator (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"): for each case, the contracted (mn|P) at the
/// molecule's geometry, the guard's value, and its fourth-order central
/// difference along each direction,
/// `(8 (f(h v) - f(-h v)) - (f(2h v) - f(-2h v))) / 12h`, written to
/// `tests/data/three_center_gradient_fd.json`. It runs only under
/// `FB_WRITE_FD_REFERENCES=1` (`fd::command`); otherwise it returns at
/// once, so no gate takes a difference.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    check_library().expect("the library is the bindings'");
    let ledger = ledger();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let mut cases = std::collections::BTreeMap::new();
    for case in CASES {
        let (_, molecule, names) = case;
        let m = molecule();
        let here = Geometry::new(&budget, &stream, &m, names);
        let gamma = gamma(here.n_ao * here.n_ao * here.n_aux);
        let value = |by: f64, v: &[f64]| {
            Geometry::new(&budget, &stream, &displaced(&m, by, v), names)
                .contracted(&budget, &stream, &gamma)
                .0
        };
        let difference = DIRECTIONS
            .iter()
            .map(|&seed| {
                let v = direction(seed, 3 * here.n_atom);
                let near = value(H, &v) - value(-H, &v);
                let far = value(2.0 * H, &v) - value(-2.0 * H, &v);
                vec![(8.0 * near - far) / (12.0 * H)]
            })
            .collect();
        let value = here.contracted(&budget, &stream, &gamma).0;
        cases.insert(
            key(case),
            fd::Case {
                value: vec![value],
                difference,
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}

/// A cell naming an atom past `n_atom` is refused before anything is
/// enqueued, naming the kernel, the cell and the atom: the accumulator still
/// holds the zeros it was given.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_stray_atom_is_refused_before_anything_is_enqueued() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let here = Geometry::new(&budget, &stream, &water(), ("cc-pvdz", "cc-pvdz-jkfit"));
    let Class {
        l: (la, lb),
        n_rec,
        records,
        pairs,
    } = &here.classes[0];
    let (pair, shell) = (&pairs[0], here.of_l(0)[0]);
    let stray = here.n_atom as i32;
    let cells = [
        pair.rec.0,
        pair.rec.1,
        shell.rec.0,
        shell.rec.1,
        pair.off.0,
        pair.off.1,
        shell.off,
        pair.atom.0,
        pair.atom.1,
        stray,
    ];
    let mut h_cells = budget.pinned::<i32>(0, cells.len());
    h_cells.copy_from_slice(&cells);
    let mut d_cells = budget.device::<i32>(0, cells.len());
    let d_gamma = device(&budget, &stream, &gamma(here.n_ao * here.n_ao * here.n_aux));
    let mut g = budget.device::<f64>(0, 3 * here.n_atom);
    stream.zero(&mut g).unwrap();
    let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = three_center_gradient_class(
            &stream,
            (*la, *lb, 0),
            *n_rec,
            records,
            here.n_aux_rec,
            &here.aux,
            1,
            h_cells,
            &mut d_cells,
            (here.n_ao, here.n_aux, here.n_atom, 1),
            &d_gamma,
            &mut g,
        );
    }))
    .expect_err("the call is refused");
    let message = refused
        .downcast_ref::<String>()
        .cloned()
        .unwrap_or_default();
    assert!(
        message.contains("fb_three_center_gradient_class: cell 0's aux atom 3"),
        "{message}"
    );
    let host = budget.pinned::<f64>(0, g.len());
    let g = stream.download(host, &g).unwrap().sync().unwrap().to_vec();
    assert!(g.iter().all(|&v| v == 0.0), "nothing was added: {g:?}");
}
