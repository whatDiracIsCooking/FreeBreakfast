//! `fb_integrals_sys::three_center_derivative_class`, the uncontracted
//! first derivative `X[k][m][n][P] = (∇_k m n|P)` (tier 4), on a skew
//! water (no symmetry to hide a sign) in cc-pVDZ / cc-pVDZ-JKFIT and in
//! cc-pVTZ / cc-pVTZ-JKFIT (f shells), and on a skew ZnH2 in cc-pVTZ /
//! cc-pVTZ-acCD-6-6 (g orbital shells, aux shells to l = 8), spherical on
//! all three indices.
//!
//! Each aux atom's block, added into a zeroed buffer by its cells, cut
//! into sub-cells toward the launcher's target as the steps cut them
//! (`common/cut.rs`; the kernel adds, so a cell's sub-cells sum to
//! it; a slot no cell writes stays zero and moves its component by the
//! slot's size), is
//! contracted on the host with a fixed random
//! spherical `Γ` and assembled over the three centres,
//! `d(mn|P)/dA_k = −[m on A] X_mn − [n on A] X_nm + [P on A] (X_mn + X_nm)`,
//! and the sum over the blocks is held to
//! `three_center_gradient_class`'s `Σ Γ_mnP d(mn|P)/dR` at the same `Γ`:
//! the same integrals, contracted in another order. Both sides sum the
//! same `N = n_ao² n_aux` products `Γ_mnP X_k,mnP` per component, and the
//! aux centre's term on this side is the bra's and the ket's with the sign
//! turned, so they differ by the rounding of those sums and by the
//! kernels' own error in each integral, which translational invariance
//! exposes: a few `ε` of the largest product `p`, with `√N` growth. The
//! bar is `16 ε √N p`, one formula for every case, printed with the
//! difference in units of `ε √N p`: water 0.34 (cc-pVDZ) and 1.79
//! (cc-pVTZ), where `16 ε √N p` is 2.1e-11, tighter than the 1e-11 of
//! max |g| (6.6e-10) it replaces; ZnH2 11.39, Zn's tight primitives
//! cancelling inside each `(gg|8)`-reach integral (and inside the f
//! classes as much), passing with a factor of 1.4. The ZnH2 case is a
//! slow case (`docs/testing.md`, "Slow cases"), 23 s in release on the
//! RTX 3080; the water's in cc-pVDZ, 0.7 s, is its family's
//! representative. Any
//! wrong slot, sign or centre moves a component by a product's own size,
//! `10¹¹` units over.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own ledger and host arrays, outside any step's body; it reads its result back, the harness waits"
)]

use crate::common::cut;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::types::Double3;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, Plain};
use fb_core_gpu::device::fast_tests;
use fb_core_gpu::device::{DeviceSlice, Stream};
use fb_integrals::df_eri::for_each_pair;
use fb_integrals_sys::{
    FB_THREE_CENTER_AUX_FIELDS, FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM,
    FB_THREE_CENTER_DERIVATIVE_CELL_FIELDS, FB_THREE_CENTER_DERIVATIVE_CELL_TARGET,
    FB_THREE_CENTER_GRADIENT_CELL_FIELDS, FB_THREE_CENTER_GRADIENT_CELL_TARGET, RECORD_F64_FIELDS,
    RECORD_I32_FIELDS, ao_offset_at, bra_at, centre_at, check_library, ket_at, mmd_records,
    rank_at, rec_begin_at, shells_len, tables_len, three_center_derivative_class,
    three_center_gradient_class,
};

/// The bar, in `ε √N` of the largest product (module docs).
const FACTOR: f64 = 16.0;
/// The seed of `Γ`.
const SEED: u64 = 0x2152;

const AUX_FIELDS: usize = FB_THREE_CENTER_AUX_FIELDS as usize;
const DERIVATIVE_CELL_FIELDS: usize = FB_THREE_CENTER_DERIVATIVE_CELL_FIELDS as usize;
const GRADIENT_CELL_FIELDS: usize = FB_THREE_CENTER_GRADIENT_CELL_FIELDS as usize;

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

/// `d` downloaded.
fn host(budget: &Budget<'_>, stream: &Stream, d: &DeviceBuf<f64>) -> Vec<f64> {
    let h = budget.pinned::<f64>(0, d.len());
    stream.download(h, d).unwrap().sync().unwrap().to_vec()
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

/// The water's records on the device and its cells' fields on the host.
struct Geometry {
    n_ao: usize,
    n_aux: usize,
    n_atom: usize,
    /// Each spherical AO's atom.
    ao_atom: Vec<usize>,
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
        let mut ao_atom = vec![0; basis.nao_sphe() as usize];
        for (s, shell) in shells.iter().enumerate() {
            let first = basis.ao_offset_sphe(s as u32) as usize;
            let width = (2 * shell.angular_momentum() + 1) as usize;
            ao_atom[first..first + width].fill(atom_of[s] as usize);
        }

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
            ao_atom,
            classes,
            n_aux_rec,
            aux: device(budget, stream, &h_aux),
            aux_shells,
        }
    }

    /// `Σ_mnP Γ_mnP d(mn|P)/dR`, `n_atom × 3`, through
    /// `three_center_gradient_class`, one launch per class.
    fn gradient(&self, budget: &Budget<'_>, stream: &Stream, gamma: &[f64]) -> Vec<f64> {
        let d_gamma = device(budget, stream, gamma);
        let mut g = budget.device::<f64>(0, 3 * self.n_atom);
        stream.zero(&mut g).unwrap();
        // One cells buffer for every launch, grown by doubling, so the
        // ledger is charged under four times the largest launch's cells:
        // it sums every byte it hands out, freed or not (`docs/memory.md`,
        // "The budget"). A buffer a launch made the g and l = 8 case charge
        // 787 MB, past a defaulted cap of 757.5 MiB on a busy RTX 3080, and
        // the budget then handed back an empty one (#4449); it charges
        // 249 MB this way.
        let mut d_cells = budget.device::<i32>(0, 0);
        for Class {
            l: (la, lb),
            n_rec,
            records,
            pairs,
        } in &self.classes
        {
            for lp in 0..=FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM {
                let shells: Vec<_> = self.aux_shells.iter().filter(|s| s.l == lp).collect();
                if shells.is_empty() {
                    continue;
                }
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
                        pair.atom.1,
                        shell.atom,
                    ];
                    for (f, v) in fields.into_iter().enumerate() {
                        cells[f * n_cell + k] = v;
                    }
                }
                let mut h_cells = budget.pinned::<i32>(0, cells.len());
                h_cells.copy_from_slice(&cells);
                if d_cells.len() < cells.len() {
                    d_cells = budget.device::<i32>(0, cells.len().max(2 * d_cells.len()));
                }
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
                        (self.n_ao, self.n_aux, self.n_atom, 1),
                        &d_gamma,
                        &mut g,
                    )
                    .expect("the gradient launch")
                    .sync()
                    .unwrap(),
                );
            }
        }
        host(budget, stream, &g)
    }

    /// Aux atom `b`'s block on the row window `rows`, `3 × n_row × n_ao ×
    /// n_blk` at the head of a zeroed buffer of `3 × n_ao × n_ao × n_blk`,
    /// and its first column, through `three_center_derivative_class`, one
    /// launch per class, its cells cut toward `target` as the steps cut them
    /// ([`cut::cut`]).
    fn block(
        &self,
        budget: &Budget<'_>,
        stream: &Stream,
        b: i32,
        (rows, target): (std::ops::Range<usize>, i32),
    ) -> (Vec<f64>, usize, usize) {
        let mine: Vec<&AuxShell> = self.aux_shells.iter().filter(|s| s.atom == b).collect();
        let aux0 = mine
            .iter()
            .map(|s| s.off)
            .min()
            .expect("the atom has aux shells");
        let n_blk: usize = mine.iter().map(|s| (2 * s.l + 1) as usize).sum();
        let n_ao = self.n_ao;
        let mut x = device(budget, stream, &vec![0.0; 3 * n_ao * n_ao * n_blk]);
        // One cells buffer for every launch, grown by doubling, as in
        // `gradient`.
        let mut d_cells = budget.device::<i32>(0, 0);
        for Class {
            l: (la, lb),
            n_rec,
            records,
            pairs,
        } in &self.classes
        {
            for lp in 0..=FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM {
                let shells: Vec<_> = mine.iter().filter(|s| s.l == lp).collect();
                if shells.is_empty() {
                    continue;
                }
                let whole: Vec<(&Pair, &AuxShell)> = pairs
                    .iter()
                    .flat_map(|p| shells.iter().map(move |s| (p, **s)))
                    .collect();
                let ranges: Vec<_> = whole.iter().map(|(p, s)| (p.rec, s.rec)).collect();
                let subs = cut::cut(&ranges, target);
                let n_cell = subs.len();
                let mut cells = vec![0; DERIVATIVE_CELL_FIELDS * n_cell];
                for (k, (c, bra, aux)) in subs.into_iter().enumerate() {
                    let (pair, shell) = whole[c];
                    let fields = [
                        bra.0,
                        bra.1,
                        aux.0,
                        aux.1,
                        pair.off.0,
                        pair.off.1,
                        shell.off - aux0,
                    ];
                    for (f, v) in fields.into_iter().enumerate() {
                        cells[f * n_cell + k] = v;
                    }
                }
                let mut h_cells = budget.pinned::<i32>(0, cells.len());
                h_cells.copy_from_slice(&cells);
                if d_cells.len() < cells.len() {
                    d_cells = budget.device::<i32>(0, cells.len().max(2 * d_cells.len()));
                }
                drop(
                    three_center_derivative_class(
                        stream,
                        (*la, *lb, lp),
                        *n_rec,
                        records,
                        self.n_aux_rec,
                        &self.aux,
                        n_cell,
                        h_cells,
                        &mut d_cells,
                        (n_ao, n_blk, rows.clone()),
                        &mut x,
                    )
                    .expect("the derivative launch")
                    .sync()
                    .unwrap(),
                );
            }
        }
        (host(budget, stream, &x), aux0 as usize, n_blk)
    }

    /// `Σ_mnP Γ_mnP d(mn|P)/dR`, `n_atom × 3`, assembled on the host from
    /// each aux atom's block over the three centres, and the largest of
    /// its products `|Γ_mnP X_k,mnP|`.
    fn assembled(&self, budget: &Budget<'_>, stream: &Stream, gamma: &[f64]) -> (Vec<f64>, f64) {
        let (n_ao, n_aux) = (self.n_ao, self.n_aux);
        let mut g = vec![0.0; 3 * self.n_atom];
        let mut largest = 0.0_f64;
        for b in 0..self.n_atom {
            let whole = (0..n_ao, FB_THREE_CENTER_DERIVATIVE_CELL_TARGET);
            let (x, aux0, n_blk) = self.block(budget, stream, b as i32, whole);
            let at =
                |k: usize, m: usize, n: usize, p: usize| x[((k * n_ao + m) * n_ao + n) * n_blk + p];
            for k in 0..3 {
                for m in 0..n_ao {
                    for n in 0..n_ao {
                        for p in 0..n_blk {
                            let w = gamma[(m * n_ao + n) * n_aux + aux0 + p];
                            let (mn, nm) = (at(k, m, n, p), at(k, n, m, p));
                            largest = largest.max((w * mn).abs()).max((w * nm).abs());
                            g[3 * self.ao_atom[m] + k] -= w * mn;
                            g[3 * self.ao_atom[n] + k] -= w * nm;
                            g[3 * b + k] += w * (mn + nm);
                        }
                    }
                }
            }
        }
        (g, largest)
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

/// The blocks assembled over the three centres against the contracted
/// gradient, for the sets `names` on `m`.
fn check(m: &Molecule, names: (&str, &str)) {
    check_library().expect("the library is the bindings'");
    let ledger = ledger();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let here = Geometry::new(&budget, &stream, m, names);
    let gamma = gamma(here.n_ao * here.n_ao * here.n_aux);
    let want = here.gradient(&budget, &stream, &gamma);
    let (got, product) = here.assembled(&budget, &stream, &gamma);

    let largest = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let worst = got
        .iter()
        .zip(&want)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    let terms = (here.n_ao * here.n_ao * here.n_aux) as f64;
    let unit = f64::EPSILON * terms.sqrt() * product;
    println!(
        "{} / {}: seed {SEED:#x}, max |g| = {largest:.3e}, max |assembled - contracted| = \
         {worst:.2e}, largest product {product:.3e}, ε √N of it {unit:.2e}, the difference in \
         it {:.2}",
        names.0,
        names.1,
        worst / unit
    );
    assert!(largest > 1e-2, "the gradient is not empty: {want:?}");
    assert!(
        got.iter().all(|v| v.is_finite()),
        "every slot of every block is written: {got:?}"
    );
    assert!(worst <= FACTOR * unit, "{got:?} against {want:?}");
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn assembled_blocks_match_the_contracted_gradient_in_cc_pvdz() {
    check(&water(), ("cc-pvdz", "cc-pvdz-jkfit"));
}

/// Slow (`docs/testing.md`, "Slow cases"): the cc-pVTZ blocks; `assembled_blocks_match_the_contracted_gradient_in_cc_pvdz` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn assembled_blocks_match_the_contracted_gradient_in_cc_pvtz() {
    if fast_tests() {
        return;
    }
    check(&water(), ("cc-pvtz", "cc-pvtz-jkfit"));
}

/// The skew ZnH2's uncontracted first derivative, every aux atom's block
/// assembled on the host, against the contracted gradient.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn assembled_blocks_match_the_contracted_gradient_at_g_and_l_8() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&zinc_hydride(), ("cc-pvtz", "cc-pvtz-accd-6-6"));
}

/// The row window: the oxygen's aux block on each orbital atom's
/// rows, the rest of the buffer zero, is the whole block's rows bit for
/// bit. The oxygen's aux shells hold every momentum the hydrogens' do, and
/// a window is of orbital rows, the same for any aux atom's block, so one
/// aux atom stands for the three at a third of the launches. Its cells are
/// launched whole (a target of 0, one sub-cell a launch's work, which no
/// cell exceeds), so each slot is one thread's adds in that thread's order
/// in both launches, the same arithmetic.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_row_window_is_the_whole_blocks_rows() {
    check_library().expect("the library is the bindings'");
    let ledger = ledger();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let here = Geometry::new(&budget, &stream, &water(), ("cc-pvdz", "cc-pvdz-jkfit"));
    let n = here.n_ao;
    let atoms: Vec<std::ops::Range<usize>> = (0..here.n_atom)
        .map(|a| {
            let at: Vec<usize> = (0..n).filter(|&m| here.ao_atom[m] == a).collect();
            at[0]..at[at.len() - 1] + 1
        })
        .collect();
    // The oxygen, aux atom 0.
    let b = 0;
    let (whole, _, n_blk) = here.block(&budget, &stream, b, (0..n, 0));
    for rows in &atoms {
        let (got, _, _) = here.block(&budget, &stream, b, (rows.clone(), 0));
        let len = 3 * rows.len() * n * n_blk;
        for k in 0..3 {
            let want = &whole[n * n_blk * (k * n + rows.start)..][..n * n_blk * rows.len()];
            let have = &got[n * n_blk * (k * rows.len())..][..n * n_blk * rows.len()];
            assert_eq!(have, want, "aux atom {b}, rows {rows:?}, axis {k}");
        }
        assert!(
            got[len..].iter().all(|&v| v == 0.0),
            "nothing past the window"
        );
        assert!(
            got[..len].iter().any(|&v| v != 0.0),
            "the window is written"
        );
    }
}

/// A cell whose aux shell lies past the block is refused before anything
/// is enqueued, naming the kernel, the cell and the block: the block still
/// holds the zeros it was given.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_aux_shell_past_the_block_is_refused_before_anything_is_enqueued() {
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
    let pair = &pairs[0];
    let shell = here
        .aux_shells
        .iter()
        .find(|s| s.l == 0)
        .expect("an s aux shell");
    let n_blk = 1;
    let cells = [
        pair.rec.0,
        pair.rec.1,
        shell.rec.0,
        shell.rec.1,
        pair.off.0,
        pair.off.1,
        1,
    ];
    let mut h_cells = budget.pinned::<i32>(0, cells.len());
    h_cells.copy_from_slice(&cells);
    let mut d_cells = budget.device::<i32>(0, cells.len());
    let mut x = budget.device::<f64>(0, 3 * here.n_ao * here.n_ao * n_blk);
    stream.zero(&mut x).unwrap();
    let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = three_center_derivative_class(
            &stream,
            (*la, *lb, 0),
            *n_rec,
            records,
            here.n_aux_rec,
            &here.aux,
            1,
            h_cells,
            &mut d_cells,
            (here.n_ao, n_blk, 0..here.n_ao),
            &mut x,
        );
    }))
    .expect_err("the call is refused");
    let message = refused
        .downcast_ref::<String>()
        .cloned()
        .unwrap_or_default();
    assert!(
        message.contains("fb_three_center_derivative_class: cell 0's aux block [1, 2)"),
        "{message}"
    );
    let x = host(&budget, &stream, &x);
    assert!(x.iter().all(|&v| v == 0.0), "nothing was written: {x:?}");
}
