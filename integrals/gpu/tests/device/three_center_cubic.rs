//! `fb_integrals_sys::three_center_cubic_class`, the three-center
//! integrals' third derivative `Σ Γ_mnP d³(mn|P)/dR_x dR_y dR_z` (tier 4),
//! at a fixed random `Γ`, spherical on all three indices, on two molecules
//! with no symmetry to hide a sign: a skew water in cc-pVDZ /
//! cc-pVDZ-acCD-6-6, whose oxygen carries orbital shells through d and aux
//! shells through g, and in cc-pVTZ / cc-pVTZ-acCD-6-6, through f and i
//! and its hydrogens d and g, so its cells reach the f classes; and a skew
//! ZnH2 in cc-pVTZ / cc-pVTZ-acCD-6-6, whose zinc carries g orbital shells
//! and aux shells through l = 8, so its cells reach every class the
//! kernels have, `la ≤ lb ≤ 4` against `lP ≤ 8`, 135 of them.
//!
//! **Against a central difference** of the Hessian `three_center_hessian_class`
//! leaves at the same `Γ`, along two seeded unit directions `v` of all the
//! atoms at once: the tensor contracted with `v` on its first index,
//! `Σ_x T[x, y, z] v_x`, against the five-point difference
//! `(8 (H(+h v) - H(-h v)) - (H(+2h v) - H(-2h v))) / 12h`, at h = 5e-4
//! bohr. The differences are taken once by `writes_the_difference_references`
//! and committed, with the Hessian at the undisplaced geometry beside them,
//! to `tests/data/three_center_cubic_fd.json` (`docs/testing.md`,
//! "Finite-difference references are generated, not recomputed"). Two
//! directions, not every coordinate: one ZnH2 direction is four Hessians,
//! each about 100 s on the RTX 3080 (`three_center_hessian.rs`), so every
//! coordinate's would be an hour.
//!
//! **Rounding.** An element of the Hessian or the tensor sums the
//! `N = n_ao² n_aux` products of `Γ` with its integrals' derivatives, each
//! formed in Cartesians and carried to the solid harmonics of its three
//! shells by columns whose 2-norm `κ_l` grows with l (1 at s and p, 1.7
//! at d, 3.9 at f, 6.9 at g, 31 at i and on to l = 8, printed;
//! `df_metric_cubic.rs` in `fb-integrals-host`), and added atomically in
//! no fixed order: a random walk of `N` terms, each rounded at `ε κ` of
//! the largest centres' term `t` it adds (read off one launch that sends
//! each centre's terms to an atom of its own, as `three_center_hessian.rs`
//! does), so `ε_H = ε √N κ t_H` on a Hessian element and
//! `ε_T = ε √N κ t_T` on a tensor element. `t` is a centres' term, not an
//! element: the kernels add each centre's component of a cell atomically,
//! and where an element's indices share an atom translational invariance
//! cancels those components down to it only after they are added.
//! `κ` is the largest `κ_la κ_lb κ_lP` over every triple of atoms, each
//! atom at its highest orbital and aux momentum, a triple all on one atom
//! among them: a displacement moves no such triple, but its cells are
//! launched and their components added and rounded all the same.
//! The water's is O f, O f and O i, 462;
//! the ZnH2's Zn g, Zn g and Zn l = 8, printed. The two-centre form adds no source: its 109 aux-slot
//! components are sums of the 56 it contracts, a few roundings of the
//! terms `t` already bounds.
//!
//! **The difference's error** is at most `18 ε_H / 12h = 1.5 ε_H / h` of
//! rounding, plus its truncation `h⁴ H⁽⁵⁾ / 30`, the Hessian's fifth
//! derivative along `v`. Every term a displacement moves couples two atoms
//! through an exponent no larger than hydrogen's largest, `μ` (67.7, its
//! largest aux exponent in cc-pVTZ-acCD-6-6, its orbital one 33.9; 26.0 in
//! cc-pVDZ-acCD-6-6), in each molecule, and each derivative reads one order up, a factor of
//! at most about `2 √μ` = 16.5, so `H⁽⁵⁾ ≤ (2 √μ)⁵ t_H`, 1.2e6 `t_H`, and
//! the truncation at h = 5e-4 is under 2.6e-9 `t_H`. The rounding part
//! falls as `1 / h` and the truncation rises as `h⁴`: at h = 5e-4 the
//! cc-pVTZ water's rounding part is 3.4e-7 `t_H` (`κ` 462, `√N` 1,091)
//! and the truncation under a hundredth of it, while at 1e-3 it would be
//! a quarter.
//! The contraction with `v` (unit, so `Σ |v_x| ≤ √(3 n_atom)`) adds at
//! most `√(3 n_atom) ε_T` on the analytic side. The bar is twice their
//! sum, every part computed from the launches' own `t` and printed.
//!
//! **The guard**: the Hessian at the undisplaced geometry against the
//! committed one, each element within `2 ε_H`, two runs' roundings. A change
//! to the Hessian kernels moves it, and fails naming the command that
//! writes the reference again.
//!
//! **Symmetric under every permutation of its indices**, within
//! `2 ε √n_add t_T`, and **summing to zero over the atoms on each
//! index**, within `4 ε √n_add t_T`. A cell's sums are reduced in the
//! warp in one fixed order and the same value is added at every ordering
//! of its triple, so two orderings' elements take the same adds and differ
//! only in their order, which the atomics leave to the run. A cell adds
//! once into each of its 729 centres' and axes' slots, so an element of
//! the summed tensor on the atoms `(a_0, a_1, a_2)` takes
//! `Π_i #{the cell's centres on a_i}` of its adds, 27 from a cell whose
//! three centres share the one atom, and the host's sum of the element's
//! 27 centres' blocks adds 27 more: `n_add` is the most any element
//! takes, counted from the launches' own cells (cut as the launches cut
//! them) and printed. Each add is rounded at `ε` of the largest centres'
//! term `t_T`, as "Rounding" takes it, so an element is a random walk
//! within `ε √n_add t_T` of the exact sum, and two of them twice that. An
//! index's sum over the atoms adds three such elements, and the aux
//! centre's components are minus the sum of the bra's and the ket's, one
//! rounding more: four. Both are printed in units of `ε √n_add t_T` and
//! of max |T|. Neither checks the aux centre, which the two-centre form
//! infers (`docs/cubic.md`, "Translational invariance"); the difference
//! does.
//!
//! Taken on the RTX 3080: the water within 4.1e-8 of a bar of 2.8e-5, its
//! asymmetry 0.26 and its sums 0.78 `ε √n_cell t_T` (2.4e-13 and 7.1e-13
//! of max |T|, 75.5), the tensor 3.5 s against the Hessian's 1.4 s; the
//! ZnH2 (`κ` 1,666, `√N` 2,503, `t_T` 1.6e5 against max |T| 20) within
//! 2.4e-7 of a bar of 1.8e-2, its asymmetry 0.04 and its sums 0.20
//! `ε √n_cell t_T`, the tensor 251 s against the Hessian's 74 s, and
//! the reference's four Hessians a direction about 300 s. On the GH200
//! (debug), the cc-pVDZ water within 1.4e-8 of a bar of 4.8e-7 (`κ` 20.7,
//! `√N` 251), the tensor 0.11 s against the Hessian's 0.04 s once the
//! kernels are loaded. With `κ`
//! over every triple, on the RTX 3080 (debug): the water within 4.1e-8 of
//! a bar of 6.2e-5 (`κ` 462); the ZnH2 within 2.4e-7 of 7.2e-2 (`κ`
//! 6,629, Zn g, Zn g and Zn l = 8). The cc-pVDZ water is the family's
//! representative; the cc-pVTZ water and the ZnH2 are slow cases
//! (`docs/testing.md`, "Slow cases").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own ledger and host arrays, outside any step's body; it reads its result back, the harness waits"
)]

use crate::common;

use std::time::Instant;

use common::{cut, fd};
use fb_basis::molecule::Molecule;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::types::Double3;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, Plain};
use fb_core_gpu::device::fast_tests;
use fb_core_gpu::device::{DeviceSlice, Stream};
use fb_integrals::df_eri::for_each_pair;
use fb_integrals_sys::{
    FB_THREE_CENTER_AUX_FIELDS, FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM,
    FB_THREE_CENTER_GRADIENT_CELL_FIELDS, FB_THREE_CENTER_HESSIAN_CELL_TARGET, RECORD_F64_FIELDS,
    RECORD_I32_FIELDS, ao_offset_at, bra_at, centre_at, check_library, ket_at, mmd_records,
    rank_at, rec_begin_at, shells_len, tables_len, three_center_cubic_class,
    three_center_hessian_class,
};

/// The step of the central difference, bohr.
const H: f64 = 5e-4;
/// The bar on the asymmetry, in units of `ε √n_add t_T` (module docs).
const SYMMETRY_FACTOR: f64 = 2.0;
/// The bar on the sums over the atoms, in the same units.
const SUM_FACTOR: f64 = 4.0;
/// The seed of `Γ`.
const SEED: u64 = 0x2798;
/// The seeds of the two directions the difference is taken along.
const DIRECTIONS: [u64; 2] = [0x2798_0001, 0x2798_0002];
/// A case's orbital and aux sets, and hydrogen's largest exponent over
/// their shells, `μ`, the bound on the exponent coupling two atoms (module
/// docs).
#[derive(Clone, Copy)]
struct Sets {
    names: (&'static str, &'static str),
    mu: f64,
}

/// cc-pVDZ / cc-pVDZ-acCD-6-6: the oxygen's orbital shells through d and
/// aux through g, the hydrogens' p and d.
const DZ: Sets = Sets {
    names: ("cc-pvdz", "cc-pvdz-accd-6-6"),
    mu: 26.02,
};
/// cc-pVTZ / cc-pVTZ-acCD-6-6 (module docs).
const TZ: Sets = Sets {
    names: ("cc-pvtz", "cc-pvtz-accd-6-6"),
    mu: 67.74,
};
/// This file's reference, `tests/data/three_center_cubic_fd.json`.
const TEST: &str = "three_center_cubic";
/// What the reference was taken at.
const TAKEN: fd::Taken = fd::Taken {
    h: H,
    seed: SEED,
    directions: DIRECTIONS,
};

const AUX_FIELDS: usize = FB_THREE_CENTER_AUX_FIELDS as usize;
const CELL_FIELDS: usize = FB_THREE_CENTER_GRADIENT_CELL_FIELDS as usize;

/// A water with no symmetry, bohr: `three_center_hessian.rs`'s.
fn water() -> Molecule {
    let m = fb_io::xyz::parse_xyz("3\n\nO 0 0 0\nH 0 0 1\nH 0 1 0\n", 0, 1).expect("an XYZ");
    moved(
        &m,
        &[[0.0, 0.0, 0.0], [1.43, 0.21, -1.07], [-1.38, 0.35, -1.12]],
    )
}

/// A zinc dihydride with no symmetry, bohr: `three_center_hessian.rs`'s,
/// the water's frame stretched to Zn–H bonds of about 2.9 bohr. Zn's
/// cc-pVTZ shells reach g and its cc-pVTZ-acCD-6-6 shells l = 8.
fn zinc_hydride() -> Molecule {
    let m = fb_io::xyz::parse_xyz("3\n\nZn 0 0 0\nH 0 0 1\nH 0 1 0\n", 0, 1).expect("an XYZ");
    moved(
        &m,
        &[[0.0, 0.0, 0.0], [2.29, 0.34, -1.71], [-2.21, 0.56, -1.79]],
    )
}

/// A case: its molecule's label, the molecule and its sets.
type Case = (&'static str, fn() -> Molecule, Sets);
/// The cases.
const CASES: [Case; 3] = [
    ("water", water, DZ),
    ("water", water, TZ),
    ("znh2", zinc_hydride, TZ),
];

/// A case's key in the reference: its label and sets.
fn key((label, _, sets): &Case) -> String {
    format!("{label}/{}/{}", sets.names.0, sets.names.1)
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

    /// The atomic adds into the most-added element of the summed tensor,
    /// and the cells every launch of a sum adds, as [`Self::derivative`]
    /// cuts them. A cell adds once into each of its 729 centres' and axes'
    /// slots, so it adds `Π_i #{its centres on a_i}` times into an element
    /// on the atoms `(a_0, a_1, a_2)`: 27 times into one all on its atom
    /// when its three centres share it, once into one whose atoms its
    /// centres match one to one. The host's sum of the split result's 27
    /// centres' blocks adds 27 more.
    fn adds(&self) -> (usize, usize) {
        let n = self.n_atom;
        let mut adds = vec![27; n * n * n];
        let mut n_cell = 0;
        for class in &self.classes {
            for lp in 0..=FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM {
                let (count, cells) = self.cells(class, lp, 0, FB_THREE_CENTER_HESSIAN_CELL_TARGET);
                n_cell += count;
                for k in 0..count {
                    let centres = [7, 8, 9].map(|f| cells[f * count + k] as usize);
                    for (e, into) in adds.iter_mut().enumerate() {
                        *into += [e / (n * n), e / n % n, e % n]
                            .iter()
                            .map(|&a| centres.iter().filter(|&&c| c == a).count())
                            .product::<usize>();
                    }
                }
            }
        }
        (adds.into_iter().max().unwrap_or(0), n_cell)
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

    /// `Σ_mnP Γ_mnP dⁿ(mn|P)/dR…`, `(3 n_atom)ⁿ` at `order` 2 (through
    /// `three_center_hessian_class`) or 3 (`three_center_cubic_class`), one
    /// launch per class, over the classes the cubic kernels have; with
    /// `split`, `(9 n_atom)ⁿ`, each centre's terms apart, the bra's at atom
    /// `A`, the ket's at `n_atom + A`, the aux shell's at `2 n_atom + A`.
    fn derivative(
        &self,
        budget: &Budget<'_>,
        stream: &Stream,
        d_gamma: &DeviceBuf<f64>,
        order: u32,
        split: bool,
    ) -> Vec<f64> {
        let (roles, step) = if split {
            (3, self.n_atom as i32)
        } else {
            (1, 0)
        };
        let len = (3 * roles * self.n_atom).pow(order);
        let mut out = budget.device::<f64>(0, len);
        stream.zero(&mut out).unwrap();
        for class in &self.classes {
            for lp in 0..=FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM {
                let (n_cell, cells) =
                    self.cells(class, lp, step, FB_THREE_CENTER_HESSIAN_CELL_TARGET);
                if n_cell == 0 {
                    continue;
                }
                let mut h_cells = budget.pinned::<i32>(0, cells.len());
                h_cells.copy_from_slice(&cells);
                let mut d_cells = budget.device::<i32>(0, cells.len());
                let l = (class.l.0, class.l.1, lp);
                let dims = (self.n_ao, self.n_aux, roles * self.n_atom);
                let (n_rec, records) = (class.n_rec, &class.records);
                let pending = if order == 2 {
                    three_center_hessian_class(
                        stream,
                        l,
                        n_rec,
                        records,
                        self.n_aux_rec,
                        &self.aux,
                        n_cell,
                        h_cells,
                        &mut d_cells,
                        (dims.0, dims.1, dims.2, 1),
                        d_gamma,
                        &mut out,
                    )
                } else {
                    three_center_cubic_class(
                        stream,
                        l,
                        n_rec,
                        records,
                        self.n_aux_rec,
                        &self.aux,
                        n_cell,
                        h_cells,
                        &mut d_cells,
                        dims,
                        d_gamma,
                        &mut out,
                    )
                };
                drop(pending.expect("the launch").sync().unwrap());
            }
        }
        let host = budget.pinned::<f64>(0, out.len());
        stream
            .download(host, &out)
            .unwrap()
            .sync()
            .unwrap()
            .to_vec()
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

/// `κ_l`, the largest 2-norm of a column of the solid harmonics at `l`
/// over its Cartesian functions.
fn kappa(l: i32) -> f64 {
    let v = SolidHarmonics::new(l);
    (0..v.nsph())
        .map(|m| v.column(m).iter().map(|t| t.c * t.c).sum::<f64>().sqrt())
        .fold(0.0_f64, f64::max)
}

/// Each atom's highest momentum in `basis`.
fn highest(basis: &BasisSet) -> Vec<i32> {
    (0..basis.natoms())
        .map(|atom| {
            let first = basis.atom_shell_offset(atom) as usize;
            basis.shells()[first..first + basis.atom_shell_count(atom) as usize]
                .iter()
                .map(|s| s.angular_momentum())
                .max()
                .unwrap_or(0)
        })
        .collect()
}

/// `κ`, the largest `κ_la κ_lb κ_lP` over every triple of atoms (module
/// docs).
fn harmonic_growth(m: &Molecule, names: (&str, &str)) -> f64 {
    let (orbital, aux) = bases(m, names);
    let (lo, lx) = (highest(&orbital), highest(&aux));
    let n = lo.len();
    let mut growth = 0.0_f64;
    for a in 0..n {
        for b in 0..n {
            for &l in &lx {
                growth = growth.max(kappa(lo[a]) * kappa(lo[b]) * kappa(l));
            }
        }
    }
    growth
}

/// The `(3 n_atom)ⁿ` sum of a split `(9 n_atom)ⁿ` result's centres' blocks,
/// `n` the `order`.
fn summed(split: &[f64], n: usize, order: u32) -> Vec<f64> {
    let side = 3 * n;
    (0..n.pow(order))
        .map(|i| {
            let idx: Vec<usize> = (0..order).map(|d| (i / n.pow(order - 1 - d)) % n).collect();
            (0..3usize.pow(order))
                .map(|r| {
                    let at = (0..order).fold(0, |acc, d| {
                        let role = (r / 3usize.pow(order - 1 - d)) % 3;
                        acc * side + role * n + idx[d as usize]
                    });
                    split[at]
                })
                .sum()
        })
        .collect()
}

/// Seconds since `start`.
fn since(start: Instant) -> f64 {
    start.elapsed().as_secs_f64()
}

/// The tensor's contraction with each direction against the committed
/// difference of the Hessian, the guard, its symmetry and its sums over the
/// atoms, for `case`.
fn check(case: Case) {
    check_library().expect("the library is the bindings'");
    let reference = fd::read(TEST, &TAKEN, &key(&case));
    let ledger = ledger();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let (label, molecule, sets) = case;
    let names = sets.names;
    let m = molecule();
    let here = Geometry::new(&budget, &stream, &m, names);
    let gamma = gamma(here.n_ao * here.n_ao * here.n_aux);
    let d_gamma = device(&budget, &stream, &gamma);
    let root_n = ((here.n_ao * here.n_ao * here.n_aux) as f64).sqrt();
    let growth = harmonic_growth(&m, names);
    let kappas: Vec<f64> = (0..=FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM)
        .map(kappa)
        .collect();
    let n = 3 * here.n_atom;

    let start = Instant::now();
    let h_centres = here.derivative(&budget, &stream, &d_gamma, 2, true);
    let h_time = since(start);
    let h = summed(&h_centres, n, 2);
    let t_h = largest(&h_centres);
    let eps_h = f64::EPSILON * root_n * growth * t_h;
    let moved_by = h
        .iter()
        .zip(&reference.value)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        moved_by <= 2.0 * eps_h,
        "the Hessian moved by {moved_by:e} (bar {:e}) since the reference was taken: write it \
         again with `{}`",
        2.0 * eps_h,
        fd::command(TEST)
    );

    let start = Instant::now();
    let t_centres = here.derivative(&budget, &stream, &d_gamma, 3, true);
    let t_time = since(start);
    let t = summed(&t_centres, n, 3);
    let t_t = largest(&t_centres);
    let eps_t = f64::EPSILON * root_n * growth * t_t;
    let (adds, n_cell) = here.adds();
    let unit = f64::EPSILON * (adds as f64).sqrt() * t_t;
    let at = |x: usize, y: usize, z: usize| (x * n + y) * n + z;

    let rounding = 1.5 * eps_h / H;
    let truncation = H.powi(4) * (2.0 * sets.mu.sqrt()).powi(5) * t_h / 30.0;
    let analytic = (n as f64).sqrt() * eps_t;
    let bar = 2.0 * (rounding + truncation + analytic);
    let mut worst = 0.0_f64;
    for (&seed, want) in DIRECTIONS.iter().zip(&reference.difference) {
        let v = direction(seed, n);
        for y in 0..n {
            for z in 0..n {
                let tv: f64 = (0..n).map(|x| t[at(x, y, z)] * v[x]).sum();
                worst = worst.max((tv - want[y * n + z]).abs());
            }
        }
    }

    let largest_t = largest(&t);
    let (mut asymmetry, mut drift) = (0.0_f64, 0.0_f64);
    for x in 0..n {
        for y in 0..n {
            for z in 0..n {
                let v = t[at(x, y, z)];
                for p in [
                    at(x, z, y),
                    at(y, x, z),
                    at(y, z, x),
                    at(z, x, y),
                    at(z, y, x),
                ] {
                    asymmetry = asymmetry.max((v - t[p]).abs());
                }
            }
        }
    }
    for k in 0..3 {
        for y in 0..n {
            for z in 0..n {
                let sums = [
                    (0..here.n_atom)
                        .map(|a| t[at(3 * a + k, y, z)])
                        .sum::<f64>(),
                    (0..here.n_atom)
                        .map(|a| t[at(y, 3 * a + k, z)])
                        .sum::<f64>(),
                    (0..here.n_atom)
                        .map(|a| t[at(y, z, 3 * a + k)])
                        .sum::<f64>(),
                ];
                drift = sums.iter().fold(drift, |d, s| d.max(s.abs()));
            }
        }
    }
    println!(
        "{label} {} / {}: n_ao {}, n_aux {}, seed {SEED:#x}, directions {DIRECTIONS:#x?}, h \
         {H:e}; Hessian {h_time:.2} s, tensor {t_time:.2} s; κ_l {kappas:.1?}, κ {growth:.1}, √N \
         {root_n:.0}; guard moved {moved_by:.2e} of {:.2e}; max |T| {largest_t:.3e}, largest \
         centres' term {t_t:.3e}; max |T v - five-point| {worst:.2e}, bar {bar:.2e} (rounding \
         {rounding:.2e}, truncation {truncation:.2e}, analytic {analytic:.2e}); asymmetry \
         {asymmetry:.2e}, {:.2e} of max |T|, {:.2} ε √n_add t_T (n_add {adds}, {n_cell} cells); \
         max |Σ_A| {drift:.2e}, {:.2e} of max |T|, {:.2} ε √n_add t_T",
        names.0,
        names.1,
        here.n_ao,
        here.n_aux,
        2.0 * eps_h,
        asymmetry / largest_t,
        asymmetry / unit,
        drift / largest_t,
        drift / unit
    );
    assert!(largest_t > 1e-2, "the tensor is not empty");
    assert!(
        worst <= bar,
        "T v misses the difference by {worst:e} > {bar:e}"
    );
    assert!(
        asymmetry <= SYMMETRY_FACTOR * unit,
        "the tensor is asymmetric by {asymmetry:e}, bar {:e}",
        SYMMETRY_FACTOR * unit
    );
    assert!(
        drift <= SUM_FACTOR * unit,
        "an index sums to {drift:e} over the atoms, bar {:e}",
        SUM_FACTOR * unit
    );
}

/// The water in cc-pVDZ, the classes through `(dd|4)`: the family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn matches_the_difference_of_the_hessian_is_symmetric_and_sums_to_zero() {
    check(CASES[0]);
}

/// The water in cc-pVTZ, the f classes: a slow case.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn matches_the_difference_of_the_hessian_at_f_and_l_6() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(CASES[1]);
}

/// The ZnH2's case, every class through `(gg|8)`: a slow case.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn matches_the_difference_of_the_hessian_at_g_and_l_8() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(CASES[2]);
}

/// The generator (`docs/testing.md`, "Finite-difference references are
/// generated, not recomputed"): for each case, the Hessian at the
/// molecule's geometry, the guard's value, and its five-point central
/// difference along each direction,
/// `(8 (H(h v) - H(-h v)) - (H(2h v) - H(-2h v))) / 12h`, written to
/// `tests/data/three_center_cubic_fd.json`. It runs only under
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
        let (label, molecule, Sets { names, .. }) = case;
        let m = molecule();
        let here = Geometry::new(&budget, &stream, &m, names);
        let gamma = gamma(here.n_ao * here.n_ao * here.n_aux);
        let d_gamma = device(&budget, &stream, &gamma);
        let value = |by: f64, v: &[f64]| {
            Geometry::new(&budget, &stream, &displaced(&m, by, v), names)
                .derivative(&budget, &stream, &d_gamma, 2, false)
        };
        let n = 3 * here.n_atom;
        let difference = DIRECTIONS
            .iter()
            .map(|&seed| {
                let v = direction(seed, n);
                let start = Instant::now();
                let (plus, minus) = (value(H, &v), value(-H, &v));
                let (far_plus, far_minus) = (value(2.0 * H, &v), value(-2.0 * H, &v));
                println!("{label}: a direction's four Hessians {:.1} s", since(start));
                (0..n * n)
                    .map(|i| {
                        (8.0 * (plus[i] - minus[i]) - (far_plus[i] - far_minus[i])) / (12.0 * H)
                    })
                    .collect()
            })
            .collect();
        cases.insert(
            key(&case),
            fd::Case {
                value: here.derivative(&budget, &stream, &d_gamma, 2, false),
                difference,
            },
        );
    }
    fd::write(TEST, &TAKEN, &cases);
}
