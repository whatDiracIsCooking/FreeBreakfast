//! `fb_integrals_sys::three_center_hessian_class`, the three-center
//! integrals' second derivative `Σ Γ_mnP d²(mn|P)/dR_x dR_y` (tier 4), on a
//! skew water (no symmetry to hide a sign) in cc-pVDZ / cc-pVDZ-JKFIT, and
//! on a skew ZnH2 in cc-pVTZ / cc-pVTZ-acCD-6-6, whose ladder holds every
//! class the kernels have, the f classes and Zn's g orbital and l = 7, 8
//! aux ones, at a fixed random `Γ`,
//! spherical on all three indices.
//!
//! The finite-difference references are committed (`docs/testing.md`,
//! "Finite-difference references are generated, not recomputed"):
//! `tests/data/three_center_hessian_fd.json`, written by
//! `writes_the_difference_references` (`common::fd::command`). Each case:
//!
//! - The second derivative along two seeded unit directions `v` over every
//!   atom, `H v` (H symmetric), against the committed fourth-order central
//!   difference (h = 1e-4 bohr) of the device's own gradient at the same
//!   `Γ`, `three_center_gradient_class`'s,
//!   `(8 (g(h v) - g(-h v)) - (g(2h v) - g(-2h v))) / 12h`. The bar is
//!   1e-7 hartree/bohr², the second-order difference's truncation error
//!   `h² g‴ / 6` at an O(10) third derivative of the gradient along a unit
//!   direction. A random `Γ` of O(1) entries has a far larger one in
//!   cc-pVTZ (the gradient's own test found the energy's third derivative
//!   about 500 there), so the bar holds the fourth-order difference, whose
//!   truncation `h⁴ g⁽⁵⁾ / 30` is far below it, as is its rounding, about
//!   `ε |g| / h`, and the analytic side's. Measured: 3.4e-10
//!   (water), 8.5e-8 (ZnH2, its derivatives larger by Zn's tight
//!   primitives), the latter the analytic Hessian's and the difference's
//!   own disagreement: it was the same over whole cells.
//! - Each row's sum over the atoms, per axis: `Σ_A H[3 A + k][y]`. No
//!   centre of (mn|P) is inferred from the others (`docs/hessian.md`, "What
//!   the gradient's rules become"), so the sum is zero only to the kernel's
//!   error in each integral and the rounding of its atomic adds: a few `ε`
//!   of the largest term it cancels, with `√N` growth over the
//!   `N = n_ao² n_aux` products of an element. That term `t` is read off the
//!   one launch, which sends each centre's terms to an atom of its own (the
//!   bra's at `A`, the ket's at `n_atom + A`, the aux shell's at
//!   `2 n_atom + A`), H the sum of each pair of centres' blocks. The bar is `4 ε √N t`, the gradient's formula, one for
//!   both cases, printed with the sum in units of `ε √N t`: water 0.05
//!   (2.1e-13), ZnH2 1.38, passing with a factor of 2.9. It is the kernel's own check of its aux centre, which
//!   the difference sees only through the gradient's.
//! - The guard: the gradient at the undisplaced geometry against the
//!   committed one, each element at the sum's bar, `4 ε √N t` with `t` the
//!   gradient's own largest centre's term: the same sums on another run or
//!   card. A change to the gradient kernels that moves the difference past
//!   its bar moves this by more, and fails naming the command that writes
//!   the reference again.
//!
//! Each launch's cells are cut toward its kernel's target as the steps cut
//! them (`common/cut.rs`). The ZnH2 case is a slow case (`docs/testing.md`,
//! "Slow cases"), 109 s in release on the RTX 3080, most of it the
//! Hessian's `ssd2eri3`, which a split speeds only about threefold
//! (`docs/measured/hessian.md`, "Deep contractions"); the water's, 0.6 s, is its
//! family's representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own ledger and host arrays, outside any step's body; it reads its result back, the harness waits"
)]

use crate::common;

use common::{cut, fd};
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::ErrorKind;
use fb_core::types::Double3;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, Plain};
use fb_core_gpu::device::fast_tests;
use fb_core_gpu::device::{DeviceSlice, Stream};
use fb_integrals::df_eri::for_each_pair;
use fb_integrals_sys::{
    FB_THREE_CENTER_AUX_FIELDS, FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM,
    FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM, FB_THREE_CENTER_GRADIENT_CELL_FIELDS,
    FB_THREE_CENTER_GRADIENT_CELL_TARGET, FB_THREE_CENTER_HESSIAN_CELL_TARGET, RECORD_F64_FIELDS,
    RECORD_I32_FIELDS, ao_offset_at, bra_at, centre_at, check_library, ket_at, mmd_records,
    rank_at, rec_begin_at, shells_len, tables_len, three_center_cubic_stack,
    three_center_derivative_stack, three_center_gradient_class, three_center_gradient_stack,
    three_center_hessian_class, three_center_hessian_stack,
};

/// The step of the central difference, bohr.
const H: f64 = 1e-4;
/// The bar against the difference, hartree/bohr².
const BAR: f64 = 1e-7;
/// The bar on a row's sum over the atoms, and the guard's, in `ε √N` of the
/// largest centres' term (module docs).
const SUM_FACTOR: f64 = 4.0;
/// The seed of `Γ`.
const SEED: u64 = 0x2151;
/// The seeds of the two directions the difference is taken along.
const DIRECTIONS: [u64; 2] = [0x2385_0001, 0x2385_0002];

const AUX_FIELDS: usize = FB_THREE_CENTER_AUX_FIELDS as usize;
const CELL_FIELDS: usize = FB_THREE_CENTER_GRADIENT_CELL_FIELDS as usize;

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
/// cc-pVTZ-acCD-6-6 shells l = 8, so its ladder holds every class the
/// kernels have, the f classes and the new ones.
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
/// spherical functions and their atoms.
struct Pair {
    rec: (i32, i32),
    off: (i32, i32),
    atom: (i32, i32),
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

        let mut classes = Vec::new();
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
                });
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

    /// The cells of class `class` against the aux shells of momentum `lp`,
    /// field-major, and their count: none when there is no such aux shell.
    /// Each cell's ket atom is moved on by `step` and its aux atom by
    /// `2 step`: with `step = n_atom`, each centre's terms land apart. The
    /// cells are cut toward the kernel's `target` as the steps cut them
    /// ([`common::cut`]).
    fn cells(&self, class: &Class, lp: i32, step: i32, target: i32) -> (usize, Vec<i32>) {
        let shells = self.of_l(lp);
        let whole: Vec<(&Pair, &AuxShell)> = class
            .pairs
            .iter()
            .flat_map(|p| shells.iter().map(move |s| (p, *s)))
            .collect();
        let ranges: Vec<_> = whole.iter().map(|(p, s)| (p.rec, s.rec)).collect();
        let subs = cut::cut(&ranges, target);
        let n_cell = subs.len();
        let mut cells = vec![0; CELL_FIELDS * n_cell];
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
        (n_cell, cells)
    }

    /// `Σ_mnP Γ_mnP d(mn|P)/dR`, `n_atom × 3`, through
    /// `three_center_gradient_class`, one launch per class; with `split`,
    /// `3 n_atom × 3`, each centre's terms apart, as [`Self::hessian`]'s.
    fn gradient(
        &self,
        budget: &Budget<'_>,
        stream: &Stream,
        d_gamma: &DeviceBuf<f64>,
        split: bool,
    ) -> Vec<f64> {
        let (roles, step) = if split {
            (3, self.n_atom as i32)
        } else {
            (1, 0)
        };
        let mut g = budget.device::<f64>(0, 3 * roles * self.n_atom);
        stream.zero(&mut g).unwrap();
        for class in &self.classes {
            for lp in 0..=FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM {
                let (n_cell, cells) =
                    self.cells(class, lp, step, FB_THREE_CENTER_GRADIENT_CELL_TARGET);
                if n_cell == 0 {
                    continue;
                }
                let mut h_cells = budget.pinned::<i32>(0, cells.len());
                h_cells.copy_from_slice(&cells);
                let mut d_cells = budget.device::<i32>(0, cells.len());
                drop(
                    three_center_gradient_class(
                        stream,
                        (class.l.0, class.l.1, lp),
                        class.n_rec,
                        &class.records,
                        self.n_aux_rec,
                        &self.aux,
                        n_cell,
                        h_cells,
                        &mut d_cells,
                        (self.n_ao, self.n_aux, roles * self.n_atom, 1),
                        d_gamma,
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

    /// `Σ_mnP Γ_mnP d²(mn|P)/dR_x dR_y`, `3 n_atom × 3 n_atom`, through
    /// `three_center_hessian_class`, one launch per class; with `split`,
    /// `9 n_atom × 9 n_atom`, each pair of centres' terms apart, the bra's
    /// at atom `A`, the ket's at `n_atom + A`, the aux shell's at
    /// `2 n_atom + A`.
    fn hessian(
        &self,
        budget: &Budget<'_>,
        stream: &Stream,
        d_gamma: &DeviceBuf<f64>,
        split: bool,
    ) -> Vec<f64> {
        let (roles, step) = if split {
            (3, self.n_atom as i32)
        } else {
            (1, 0)
        };
        let n = 3 * roles * self.n_atom;
        let mut h = budget.device::<f64>(0, n * n);
        stream.zero(&mut h).unwrap();
        for class in &self.classes {
            for lp in 0..=FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM {
                let (n_cell, cells) =
                    self.cells(class, lp, step, FB_THREE_CENTER_HESSIAN_CELL_TARGET);
                if n_cell == 0 {
                    continue;
                }
                let mut h_cells = budget.pinned::<i32>(0, cells.len());
                h_cells.copy_from_slice(&cells);
                let mut d_cells = budget.device::<i32>(0, cells.len());
                drop(
                    three_center_hessian_class(
                        stream,
                        (class.l.0, class.l.1, lp),
                        class.n_rec,
                        &class.records,
                        self.n_aux_rec,
                        &self.aux,
                        n_cell,
                        h_cells,
                        &mut d_cells,
                        (self.n_ao, self.n_aux, roles * self.n_atom, 1),
                        d_gamma,
                        &mut h,
                    )
                    .expect("the Hessian launch")
                    .sync()
                    .unwrap(),
                );
            }
        }
        let host = budget.pinned::<f64>(0, h.len());
        stream.download(host, &h).unwrap().sync().unwrap().to_vec()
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
const TEST: &str = "three_center_hessian";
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

/// The largest of `x`'s magnitudes.
fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}

/// The analytic second derivative along each direction against the
/// committed difference of the gradient, each row's sum over the atoms,
/// and the guard, for `label`'s case.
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
    let d_gamma = device(&budget, &stream, &gamma);
    let terms = (here.n_ao * here.n_ao * here.n_aux) as f64;
    let n = 3 * here.n_atom;

    // One launch a class, each centre's terms apart; the gradient is their
    // sum per atom, and the Hessian below each pair of centres' blocks'.
    let g_centres = here.gradient(&budget, &stream, &d_gamma, true);
    let g: Vec<f64> = (0..n)
        .map(|x| (0..3).map(|r| g_centres[r * n + x]).sum())
        .collect();
    let g_unit = f64::EPSILON * terms.sqrt() * largest(&g_centres);
    let moved_by = g
        .iter()
        .zip(&reference.value)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        moved_by <= SUM_FACTOR * g_unit,
        "the gradient moved by {moved_by:e} (bar {:e}) since the reference was taken: write \
         it again with `{}`",
        SUM_FACTOR * g_unit,
        fd::command(TEST)
    );

    let centres = here.hessian(&budget, &stream, &d_gamma, true);
    let got: Vec<f64> = (0..n * n)
        .map(|i| {
            let (x, y) = (i / n, i % n);
            (0..9)
                .map(|rs| centres[((rs / 3) * n + x) * 3 * n + (rs % 3) * n + y])
                .sum()
        })
        .collect();
    // Along each direction v, H v (H symmetric) against the committed
    // difference of the gradient along v.
    let mut worst = 0.0_f64;
    for (seed, want) in DIRECTIONS.iter().zip(&reference.difference) {
        let v = direction(*seed, n);
        for y in 0..n {
            let hv: f64 = (0..n).map(|x| got[x * n + y] * v[x]).sum();
            worst = worst.max((hv - want[y]).abs());
        }
    }
    let largest_h = largest(&got);
    let largest_sum = (0..n)
        .flat_map(|y| (0..3).map(move |k| (y, k)))
        .map(|(y, k)| {
            (0..here.n_atom)
                .map(|a| got[(3 * a + k) * n + y])
                .sum::<f64>()
                .abs()
        })
        .fold(0.0_f64, f64::max);
    let scale = largest(&centres);
    let unit = f64::EPSILON * terms.sqrt() * scale;
    println!(
        "{label} {} / {}: seed {SEED:#x}, directions {DIRECTIONS:#x?}, guard moved \
         {moved_by:.2e} of {:.2e}, max |H| = {largest_h:.3e}, max |H v - difference| = \
         {worst:.2e}, max |Σ_A H[3A + k][y]| = {largest_sum:.2e}, largest centres' term \
         {scale:.3e}, ε √N of it {unit:.2e}, the sum in it {:.2}",
        names.0,
        names.1,
        SUM_FACTOR * g_unit,
        largest_sum / unit
    );
    assert!(largest_h > 1e-2, "the Hessian is not empty: {got:?}");
    assert!(
        worst <= BAR,
        "H v misses the difference by {worst:e}: {got:?}"
    );
    assert!(
        largest_sum <= SUM_FACTOR * unit,
        "a row sums to {largest_sum:e} over the atoms"
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn matches_the_difference_of_the_gradient_and_sums_to_zero_in_cc_pvdz() {
    check("water");
}

/// A skew ZnH2 in cc-pVTZ / cc-pVTZ-acCD-6-6, the whole ladder through
/// `(gg|8)`, against its committed difference of the gradient.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn matches_the_difference_of_the_gradient_and_sums_to_zero_at_g_and_l_8() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check("znh2");
}

/// The generator (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"): for each case, the gradient at the
/// molecule's geometry, the guard's value, and its fourth-order central
/// difference along each direction,
/// `(8 (g(h v) - g(-h v)) - (g(2h v) - g(-2h v))) / 12h`, written to
/// `tests/data/three_center_hessian_fd.json`. It runs only under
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
        let d_gamma = device(&budget, &stream, &gamma);
        let value = |by: f64, v: &[f64]| {
            Geometry::new(&budget, &stream, &displaced(&m, by, v), names)
                .gradient(&budget, &stream, &d_gamma, false)
        };
        let n = 3 * here.n_atom;
        let difference = DIRECTIONS
            .iter()
            .map(|&seed| {
                let v = direction(seed, n);
                let (plus, minus) = (value(H, &v), value(-H, &v));
                let (far_plus, far_minus) = (value(2.0 * H, &v), value(-2.0 * H, &v));
                (0..n)
                    .map(|y| {
                        (8.0 * (plus[y] - minus[y]) - (far_plus[y] - far_minus[y])) / (12.0 * H)
                    })
                    .collect()
            })
            .collect();
        cases.insert(
            key(case),
            fd::Case {
                value: here.gradient(&budget, &stream, &d_gamma, false),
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
    let class = &here.classes[0];
    // The class's first cell alone, its last field, the aux shell's atom,
    // one past the molecule's.
    let (n_cell, all) = here.cells(class, 0, 0, FB_THREE_CENTER_HESSIAN_CELL_TARGET);
    let mut one: Vec<i32> = (0..CELL_FIELDS).map(|f| all[f * n_cell]).collect();
    one[CELL_FIELDS - 1] = here.n_atom as i32;
    let mut h_cells = budget.pinned::<i32>(0, one.len());
    h_cells.copy_from_slice(&one);
    let mut d_cells = budget.device::<i32>(0, one.len());
    let d_gamma = device(&budget, &stream, &gamma(here.n_ao * here.n_ao * here.n_aux));
    let n = 3 * here.n_atom;
    let mut h = budget.device::<f64>(0, n * n);
    stream.zero(&mut h).unwrap();
    let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = three_center_hessian_class(
            &stream,
            (class.l.0, class.l.1, 0),
            class.n_rec,
            &class.records,
            here.n_aux_rec,
            &here.aux,
            1,
            h_cells,
            &mut d_cells,
            (here.n_ao, here.n_aux, here.n_atom, 1),
            &d_gamma,
            &mut h,
        );
    }))
    .expect_err("the call is refused");
    let message = refused
        .downcast_ref::<String>()
        .cloned()
        .unwrap_or_default();
    assert!(
        message.contains("fb_three_center_hessian_class: cell 0's aux atom 3"),
        "{message}"
    );
    let host = budget.pinned::<f64>(0, h.len());
    let h = stream.download(host, &h).unwrap().sync().unwrap().to_vec();
    assert!(h.iter().all(|&v| v == 0.0), "nothing was added: {h:?}");
}

/// Every derivative kernel reports its per-lane stack, which a pass orders
/// its launches by, largest first (`docs/memory.md`, "Caps and margins"):
/// each class of the tables at one and at two densities, `(pp|3)`'s
/// Hessian kernels a nonzero one, and a class past the tables is refused
/// as `Unsupported`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_derivative_kernel_reports_its_stack() {
    let _card = fb_core_gpu::device::hold_the_card();
    check_library().unwrap();
    let max = FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM;
    for lb in 0..=max {
        for la in 0..=lb {
            for lp in 0..=FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM {
                let class = (la, lb, lp);
                three_center_derivative_stack(0, class).unwrap();
                three_center_cubic_stack(0, class).unwrap();
                for n_dens in [1, 2] {
                    three_center_gradient_stack(0, class, n_dens).unwrap();
                    three_center_hessian_stack(0, class, n_dens).unwrap();
                }
            }
        }
    }
    for n_dens in [1, 2] {
        let stack = three_center_hessian_stack(0, (1, 1, 3), n_dens).unwrap();
        assert!(stack > 0, "(pp|3) at {n_dens}: {stack} bytes");
    }
    let past = three_center_hessian_stack(0, (0, max + 1, 0), 1).unwrap_err();
    assert_eq!(past.kind, ErrorKind::Unsupported, "{}", past.message);
}
