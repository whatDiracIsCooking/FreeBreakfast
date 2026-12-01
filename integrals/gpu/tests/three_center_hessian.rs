//! `fb_integrals_sys::three_center_hessian_class`, the three-center
//! integrals' second derivative `Σ Γ_mnP d²(mn|P)/dR_x dR_y` (tier 4), on a
//! skew water (no symmetry to hide a sign) in cc-pVDZ / cc-pVDZ-JKFIT and in
//! cc-pVTZ / cc-pVTZ-JKFIT (f shells in the orbital set, g in the aux), at a
//! fixed random `Γ`, spherical on all three indices.
//!
//! - Against a central difference (h = 1e-4 bohr) of the device's own
//!   gradient at the same `Γ`, `three_center_gradient_class`'s: the
//!   fourth-order one, `(8 (g(h) - g(-h)) - (g(2h) - g(-2h))) / 12h`. The
//!   bar is 1e-7 hartree/bohr², the second-order difference's truncation
//!   error `h² g‴ / 6` at an O(10) third derivative of the gradient. A
//!   random `Γ` of O(1) entries has a far larger one in cc-pVTZ (the
//!   gradient's own test found the energy's third derivative about 500
//!   there), which would put the second-order difference over the bar
//!   by its truncation alone, so the bar holds the fourth-order difference,
//!   whose truncation, `h⁴ g⁽⁵⁾ / 30`, is far below it, as is its rounding,
//!   about `ε |g| / h`, and the analytic side's.
//! - Each row's sum over the atoms, per axis: `Σ_A H[3 A + k][y]`. No
//!   centre of (mn|P) is inferred from the others (`docs/hessian.md`, "What
//!   the gradient's rules become"), so the sum is zero only to the rounding
//!   of the kernel's atomic adds, about `√N ε` of the largest add over N of
//!   them: under 1e-11. It is the kernel's own check of its aux centre,
//!   which the difference sees only through the gradient's.
//!
//! The cc-pVTZ case is a slow case (`docs/testing.md`, "Slow cases"): 36
//! gradients over the whole ladder of a cc-pVTZ water; the cc-pVDZ case is
//! its family's representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own ledger and host arrays, outside any step's run; it reads its result back, the harness waits"
)]

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::types::Double3;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, Plain};
use fb_core_gpu::device::{DeviceSlice, Stream};
use fb_integrals::df_eri::for_each_pair;
use fb_integrals_sys::{
    FB_THREE_CENTER_AUX_FIELDS, FB_THREE_CENTER_GRADIENT_CELL_FIELDS, RECORD_F64_FIELDS,
    RECORD_I32_FIELDS, ao_offset_at, bra_at, centre_at, check_library, ket_at, mmd_records,
    rank_at, rec_begin_at, shells_len, tables_len, three_center_gradient_class,
    three_center_hessian_class,
};

/// The step of the central difference, bohr.
const H: f64 = 1e-4;
/// The bar against the difference, hartree/bohr².
const BAR: f64 = 1e-7;
/// The bar on a row's sum over the atoms.
const SUM_BAR: f64 = 1e-11;
/// The seed of `Γ`.
const SEED: u64 = 0x2151;

const AUX_FIELDS: usize = FB_THREE_CENTER_AUX_FIELDS as usize;
const CELL_FIELDS: usize = FB_THREE_CENTER_GRADIENT_CELL_FIELDS as usize;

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
    fn cells(&self, class: &Class, lp: i32) -> (usize, Vec<i32>) {
        let shells = self.of_l(lp);
        let n_cell = class.pairs.len() * shells.len();
        let mut cells = vec![0; CELL_FIELDS * n_cell];
        for (k, (pair, shell)) in class
            .pairs
            .iter()
            .flat_map(|p| shells.iter().map(move |s| (p, s)))
            .enumerate()
        {
            let fields = [
                pair.rec.0,
                pair.rec.1,
                shell.rec.0,
                shell.rec.1,
                pair.off.0,
                pair.off.1,
                shell.off,
                pair.atom.0,
                pair.atom.1,
                shell.atom,
            ];
            for (f, v) in fields.into_iter().enumerate() {
                cells[f * n_cell + k] = v;
            }
        }
        (n_cell, cells)
    }

    /// `Σ_mnP Γ_mnP d(mn|P)/dR`, `n_atom × 3`, through
    /// `three_center_gradient_class`, one launch per class.
    fn gradient(&self, budget: &Budget<'_>, stream: &Stream, d_gamma: &DeviceBuf<f64>) -> Vec<f64> {
        let mut g = budget.device::<f64>(0, 3 * self.n_atom);
        stream.zero(&mut g).unwrap();
        for class in &self.classes {
            for lp in 0..=6 {
                let (n_cell, cells) = self.cells(class, lp);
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
                        (self.n_ao, self.n_aux, self.n_atom),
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
    /// `three_center_hessian_class`, one launch per class.
    fn hessian(&self, budget: &Budget<'_>, stream: &Stream, d_gamma: &DeviceBuf<f64>) -> Vec<f64> {
        let n = 3 * self.n_atom;
        let mut h = budget.device::<f64>(0, n * n);
        stream.zero(&mut h).unwrap();
        for class in &self.classes {
            for lp in 0..=6 {
                let (n_cell, cells) = self.cells(class, lp);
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
                        (self.n_ao, self.n_aux, self.n_atom),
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

/// `Γ`, `n_ao × n_ao × n_aux` uniform in [-1, 1) from [`SEED`]
/// (splitmix64), with no symmetry in `(m, n)`.
fn gamma(len: usize) -> Vec<f64> {
    let mut state = SEED;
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

/// The analytic second derivative against the central difference of the
/// gradient, and each row's sum over the atoms, for the sets `names` on the
/// skew water.
fn check(names: (&str, &str)) {
    check_library().expect("the library is the bindings'");
    let ledger = ledger();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let m = water();
    let here = Geometry::new(&budget, &stream, &m, names);
    let gamma = gamma(here.n_ao * here.n_ao * here.n_aux);
    let d_gamma = device(&budget, &stream, &gamma);
    let got = here.hessian(&budget, &stream, &d_gamma);
    let n = 3 * here.n_atom;

    let at: Vec<[f64; 3]> = m
        .atoms()
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    let value = |at: &[[f64; 3]]| {
        Geometry::new(&budget, &stream, &moved(&m, at), names).gradient(&budget, &stream, &d_gamma)
    };
    // Row x of the difference is d g / dR_x; H is symmetric, so it is
    // compared with row x of the kernel's.
    let mut want = Vec::with_capacity(n * n);
    for a in 0..at.len() {
        for k in 0..3 {
            let shifted = |by: f64| {
                let mut at = at.clone();
                at[a][k] += by;
                value(&at)
            };
            let (plus, minus) = (shifted(H), shifted(-H));
            let (far_plus, far_minus) = (shifted(2.0 * H), shifted(-2.0 * H));
            want.extend(
                (0..n).map(|y| {
                    (8.0 * (plus[y] - minus[y]) - (far_plus[y] - far_minus[y])) / (12.0 * H)
                }),
            );
        }
    }

    let worst = got
        .iter()
        .zip(&want)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    let largest = got.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let largest_sum = (0..n)
        .flat_map(|y| (0..3).map(move |k| (y, k)))
        .map(|(y, k)| {
            (0..here.n_atom)
                .map(|a| got[(3 * a + k) * n + y])
                .sum::<f64>()
                .abs()
        })
        .fold(0.0_f64, f64::max);
    println!(
        "{} / {}: seed {SEED:#x}, max |H| = {largest:.3e}, max |analytic - difference| = \
         {worst:.2e}, max |Σ_A H[3A + k][y]| = {largest_sum:.2e}",
        names.0, names.1
    );
    assert!(largest > 1e-2, "the Hessian is not empty: {got:?}");
    assert!(worst <= BAR, "{got:?} against {want:?}");
    assert!(
        largest_sum <= SUM_BAR,
        "a row sums to {largest_sum:e} over the atoms"
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn matches_the_difference_of_the_gradient_and_sums_to_zero_in_cc_pvdz() {
    check(("cc-pvdz", "cc-pvdz-jkfit"));
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn matches_the_difference_of_the_gradient_and_sums_to_zero_in_cc_pvtz() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(("cc-pvtz", "cc-pvtz-jkfit"));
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
    let (n_cell, all) = here.cells(class, 0);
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
            (here.n_ao, here.n_aux, here.n_atom),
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
