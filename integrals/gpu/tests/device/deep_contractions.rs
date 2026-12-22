//! A probe (#2527), not a check: per-launch time and cell count of
//! the three-center kernel families, one launch per class `(la, lb, lP)`,
//! with each cell whole and with its record ranges split into sub-cells.
//! Its tables are `docs/measured/hessian.md`, "Deep contractions".
//!
//! The families are the DF energy's B build (`ssperi3`,
//! [`three_center_spherical_class`]), the gradient (`ssgeri3`,
//! [`three_center_gradient_class`]), the derivative J/K's blocks
//! (`ssxeri3`, [`three_center_derivative_class`], one block an aux atom as
//! `jk_derivative.rs` makes them) and the Hessian (`ssd2eri3`,
//! [`three_center_hessian_class`]), each over every shell pair of the
//! basis, unscreened, at a fixed random `Γ`. A cell is one (shell pair,
//! aux shell); a sub-cell is a sub-range of its bra records (primitive
//! pairs) and of its aux records (aux primitives). `ssgeri3` and
//! `ssd2eri3` add into G and H atomically, so a split is exact, and the
//! probe compares the split pass with the whole one. `ssxeri3` adds into
//! X atomically too (#2535), so its split is exact as well, but the probe
//! writes every launch into one X it never zeroes and times it alone;
//! `jk_derivative_device` holds its values. `ssperi3` adds into B
//! atomically too (#2537), and the probe likewise writes every launch into
//! one batch it never zeroes and times it alone; the DF energy's device
//! tests hold the build's values.
//!
//! Each launch is timed from its cells' upload to its end, the stream
//! synced before and after. It is a device case that returns at once
//! unless `FB_PROBE_SYSTEM` is set, so no gate runs it. Run one system at
//! a time under the card lock, in release:
//!
//! ```text
//! FB_PROBE_SYSTEM=znh2 FB_PROBE_FAMILIES=ssgeri3,ssd2eri3 \
//!   cargo test --release -p fb-integrals --test deep_contractions \
//!   -- --ignored --nocapture --test-threads=1
//! ```
//!
//! `FB_PROBE_SYSTEM` is `znh2` (cc-pVDZ / cc-pVDZ-acCD-6-6), `zngly2`
//! (the same sets on `tests/data/zn_gly2.xyz`) or `gly5` (cc-pVDZ /
//! cc-pVDZ-JKFIT); `FB_PROBE_FAMILIES` a comma list of the four, all by
//! default; `FB_PROBE_TOP` the slowest launches re-timed split, 3 by
//! default; `FB_PROBE_FLOOR`, set, the exact families' whole pass again
//! and their aux split's, for the agreement's noise floor; `FB_PROBE_ALL`,
//! set, every launch whole and under the budget, to compare two builds
//! class by class.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a probe's own ledger, host arrays and printout, outside any step's body"
)]

use std::time::Instant;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, Plain};
use fb_core_gpu::device::{DeviceSlice, Stream};
use fb_integrals::df_eri::for_each_pair;
use fb_integrals_sys::{
    FB_THREE_CENTER_AUX_FIELDS, FB_THREE_CENTER_GRADIENT_CELL_TARGET,
    FB_THREE_CENTER_HESSIAN_CELL_TARGET, FB_THREE_CENTER_PACKED_CELL_TARGET, RECORD_F64_FIELDS,
    RECORD_I32_FIELDS, ao_offset_at, bra_at, centre_at, check_library, ket_at, mmd_records,
    rank_at, rec_begin_at, shells_len, tables_len, three_center_derivative_class,
    three_center_gradient_class, three_center_hessian_class, three_center_spherical_class,
};

const AUX_FIELDS: usize = FB_THREE_CENTER_AUX_FIELDS as usize;
/// The most cells a probe launch is made with.
const MAX_CELLS: i64 = 16_000_000;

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

/// `d` read back.
fn host(budget: &Budget<'_>, stream: &Stream, d: &DeviceBuf<f64>) -> Vec<f64> {
    let h = budget.pinned::<f64>(0, d.len());
    stream.download(h, d).unwrap().sync().unwrap().to_vec()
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

/// One shell pair: its record range, its shells' first spherical
/// functions, their atoms, and whether it is diagonal.
struct Pair {
    rec: (i32, i32),
    off: (i32, i32),
    atom: (i32, i32),
    diag: bool,
}

/// One class `(la, lb)`: its record count, its records on the device and
/// its pairs.
struct Class {
    l: (i32, i32),
    n_rec: usize,
    records: DeviceBuf<f64>,
    pairs: Vec<Pair>,
}

/// One aux shell.
struct AuxShell {
    rec: (i32, i32),
    off: i32,
    atom: i32,
    l: i32,
}

/// The molecule's records on the device and its cells' fields.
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
        let basis = fb_io::basis::resolve_basis(names.0)
            .expect("a carried basis")
            .primitive_normalized()
            .place(m)
            .expect("the basis covers the molecule");
        let aux = fb_io::basis::resolve_aux_basis(names.1)
            .expect("a carried aux basis")
            .primitive_normalized()
            .place(m)
            .expect("the aux basis covers the molecule");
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
                    diag: bra == ket,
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
}

/// How a launch's cells are split.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Split {
    /// Each cell whole: the production launch.
    Whole,
    /// One aux record (aux primitive) a sub-cell.
    Aux,
    /// One aux record and one bra record (primitive pair) a sub-cell.
    AuxBra,
    /// Toward `target` sub-cells a launch: a sub-cell's work (bra records
    /// × aux records) at most `W = ⌈Σ work / target⌉`, the aux range cut
    /// first, then the bra range.
    Budget(usize),
}

/// `⌈a / b⌉` for positive `a` and `b`.
fn up(a: i64, b: i64) -> i64 {
    (a + b - 1) / b
}

/// `n` cut into `k` near-equal contiguous ranges from `r.0`.
fn cut(r: (i32, i32), k: i32) -> Vec<(i32, i32)> {
    let n = r.1 - r.0;
    let k = k.clamp(1, n.max(1));
    let size = (n + k - 1) / k;
    (0..k)
        .map(|i| (r.0 + i * size, (r.0 + (i + 1) * size).min(r.1)))
        .filter(|(a, b)| a < b)
        .collect()
}

/// A cell's (bra, aux) record ranges into sub-cells under `split`, `w`
/// the budget's per-sub-cell work.
fn sub_cells(
    bra: (i32, i32),
    aux: (i32, i32),
    split: Split,
    w: i64,
) -> Vec<((i32, i32), (i32, i32))> {
    let (nb, na) = (i64::from(bra.1 - bra.0), i64::from(aux.1 - aux.0));
    let (bras, auxes) = match split {
        Split::Whole => (vec![bra], vec![aux]),
        Split::Aux => (vec![bra], cut(aux, na as i32)),
        Split::AuxBra => (cut(bra, nb as i32), cut(aux, na as i32)),
        Split::Budget(_) => {
            let ka = up(nb * na, w).min(na).max(1);
            let auxes = cut(aux, ka as i32);
            let ca = up(na, ka);
            let kb = up(nb * ca, w).min(nb).max(1);
            (cut(bra, kb as i32), auxes)
        }
    };
    bras.iter()
        .flat_map(|&b| auxes.iter().map(move |&a| (b, a)))
        .collect()
}

/// The kernel families.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Family {
    Ssperi3,
    Ssgeri3,
    Ssxeri3,
    Ssd2eri3,
}

impl Family {
    fn name(self) -> &'static str {
        match self {
            Family::Ssperi3 => "ssperi3",
            Family::Ssgeri3 => "ssgeri3",
            Family::Ssxeri3 => "ssxeri3",
            Family::Ssd2eri3 => "ssd2eri3",
        }
    }

    fn target(self) -> usize {
        match self {
            // The launcher headers' targets: a thread-a-cell family's is
            // the gradient's, `ssperi3`'s and `ssd2eri3`'s their own.
            Family::Ssd2eri3 => FB_THREE_CENTER_HESSIAN_CELL_TARGET as usize,
            Family::Ssperi3 => FB_THREE_CENTER_PACKED_CELL_TARGET as usize,
            _ => FB_THREE_CENTER_GRADIENT_CELL_TARGET as usize,
        }
    }

    fn max_l(self) -> (i32, i32) {
        match self {
            Family::Ssperi3 => (4, 8),
            _ => (3, 6),
        }
    }
}

/// One launch's measurement.
struct Launch {
    l: (i32, i32, i32),
    atom: i32,
    n_cell: usize,
    secs: f64,
}

/// The buffers a pass writes, sized once.
struct Out {
    gamma: DeviceBuf<f64>,
    acc: DeviceBuf<f64>,
    eri3: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
}

impl Geometry {
    /// The aux shells a launch reads: those of momentum `lp`, on atom
    /// `atom` when given (`ssxeri3`'s blocks).
    fn shells(&self, lp: i32, atom: Option<i32>) -> Vec<&AuxShell> {
        self.aux_shells
            .iter()
            .filter(|s| s.l == lp && atom.is_none_or(|a| s.atom == a))
            .collect()
    }

    /// One launch of `family` for class `c` against momentum `lp` (and
    /// aux atom `atom` for `ssxeri3`) under `split`; `None` with no cell.
    #[allow(clippy::too_many_arguments, reason = "a probe's one launch")]
    fn launch(
        &self,
        stream: &Stream,
        family: Family,
        class: &Class,
        lp: i32,
        atom: Option<i32>,
        split: Split,
        out: &mut Out,
    ) -> Option<Launch> {
        let shells = self.shells(lp, atom);
        if shells.is_empty() || class.pairs.is_empty() {
            return None;
        }
        let ns = (2 * class.l.0 + 1) * (2 * class.l.1 + 1);
        let n_blk: usize = match atom {
            Some(a) => self
                .aux_shells
                .iter()
                .filter(|s| s.atom == a)
                .map(|s| (2 * s.l + 1) as usize)
                .sum(),
            None => 0,
        };
        let blk0 = match atom {
            Some(a) => self
                .aux_shells
                .iter()
                .filter(|s| s.atom == a)
                .map(|s| s.off)
                .min()
                .unwrap_or(0),
            None => 0,
        };
        // The cells a whole-record split makes, counted first: past
        // MAX_CELLS the launch is not made.
        if split == Split::AuxBra {
            let count: i64 = class
                .pairs
                .iter()
                .map(|p| i64::from(p.rec.1 - p.rec.0))
                .sum::<i64>()
                * shells
                    .iter()
                    .map(|s| i64::from(s.rec.1 - s.rec.0))
                    .sum::<i64>();
            if count > MAX_CELLS {
                eprintln!("  (aux+bra skipped: {count} cells)");
                return None;
            }
        }
        let total: i64 = class
            .pairs
            .iter()
            .map(|p| i64::from(p.rec.1 - p.rec.0))
            .sum::<i64>()
            * shells
                .iter()
                .map(|s| i64::from(s.rec.1 - s.rec.0))
                .sum::<i64>();
        let w = match split {
            Split::Budget(t) => up(total, t as i64).max(1),
            _ => 1,
        };
        let mut rows: Vec<Vec<i32>> = Vec::new();
        for (i, pair) in class.pairs.iter().enumerate() {
            for s in &shells {
                for (b, a) in sub_cells(pair.rec, s.rec, split, w) {
                    rows.push(match family {
                        Family::Ssperi3 => vec![
                            b.0,
                            b.1,
                            a.0,
                            a.1,
                            i as i32 * ns * self.n_aux as i32 + s.off,
                            i32::from(pair.diag),
                        ],
                        Family::Ssxeri3 => {
                            vec![b.0, b.1, a.0, a.1, pair.off.0, pair.off.1, s.off - blk0]
                        }
                        _ => vec![
                            b.0,
                            b.1,
                            a.0,
                            a.1,
                            pair.off.0,
                            pair.off.1,
                            s.off,
                            pair.atom.0,
                            pair.atom.1,
                            s.atom,
                        ],
                    });
                }
            }
        }
        let n_cell = rows.len();
        let fields = rows[0].len();
        // The cells' buffers from a ledger of their own: a ledger counts
        // the bytes it ever gave, so one per launch keeps the run's many
        // launches under the cap.
        let cell_ledger = ledger();
        let budget = cell_ledger.budget("cells");
        let mut h = budget.pinned::<i32>(0, fields * n_cell);
        for (k, row) in rows.iter().enumerate() {
            for (f, v) in row.iter().enumerate() {
                h[f * n_cell + k] = *v;
            }
        }
        let mut d_cells = budget.device::<i32>(0, fields * n_cell);
        let l = (class.l.0, class.l.1, lp);
        let dims = (self.n_ao, self.n_aux, self.n_atom);
        stream.sync().unwrap();
        let t = Instant::now();
        let flight = match family {
            Family::Ssperi3 => three_center_spherical_class(
                stream,
                l,
                class.n_rec,
                &class.records,
                self.n_aux_rec,
                &self.aux,
                n_cell,
                h,
                &mut d_cells,
                (class.pairs.len() * ns as usize, self.n_aux),
                &mut out.eri3,
            ),
            Family::Ssgeri3 => three_center_gradient_class(
                stream,
                l,
                class.n_rec,
                &class.records,
                self.n_aux_rec,
                &self.aux,
                n_cell,
                h,
                &mut d_cells,
                (dims.0, dims.1, dims.2, 1),
                &out.gamma,
                &mut out.acc,
            ),
            Family::Ssxeri3 => three_center_derivative_class(
                stream,
                l,
                class.n_rec,
                &class.records,
                self.n_aux_rec,
                &self.aux,
                n_cell,
                h,
                &mut d_cells,
                (self.n_ao, n_blk, 0..self.n_ao),
                &mut out.x,
            ),
            Family::Ssd2eri3 => three_center_hessian_class(
                stream,
                l,
                class.n_rec,
                &class.records,
                self.n_aux_rec,
                &self.aux,
                n_cell,
                h,
                &mut d_cells,
                (dims.0, dims.1, dims.2, 1),
                &out.gamma,
                &mut out.acc,
            ),
        }
        .expect("the launch");
        drop(flight.sync().unwrap());
        stream.sync().unwrap();
        Some(Launch {
            l,
            atom: atom.unwrap_or(-1),
            n_cell,
            secs: t.elapsed().as_secs_f64(),
        })
    }

    /// Every launch of `family` under `split`: each class against each
    /// aux momentum (and each aux atom for `ssxeri3`).
    fn pass(&self, stream: &Stream, family: Family, split: Split, out: &mut Out) -> Vec<Launch> {
        stream.zero(&mut out.acc).unwrap();
        let (max_l, max_lp) = family.max_l();
        let atoms: Vec<Option<i32>> = match family {
            Family::Ssxeri3 => (0..self.n_atom as i32).map(Some).collect(),
            _ => vec![None],
        };
        let mut all = Vec::new();
        for class in &self.classes {
            if class.l.1 > max_l {
                continue;
            }
            for lp in 0..=max_lp {
                for &atom in &atoms {
                    if let Some(l) = self.launch(stream, family, class, lp, atom, split, out) {
                        all.push(l);
                    }
                }
            }
        }
        all
    }
}

/// `len` numbers uniform in [-1, 1) (splitmix64).
fn uniform(len: usize) -> Vec<f64> {
    let mut state = 0x2527u64;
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

/// The system `FB_PROBE_SYSTEM` names: its molecule and its sets.
fn system() -> (String, Molecule, (&'static str, &'static str)) {
    let name = std::env::var("FB_PROBE_SYSTEM").unwrap_or_else(|_| "znh2".into());
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let (path, names) = match name.as_str() {
        "znh2" => ("tests/data/znh2.xyz", ("cc-pvdz", "cc-pvdz-accd-6-6")),
        "zngly2" => (
            "integrals/gpu/tests/data/zn_gly2.xyz",
            ("cc-pvdz", "cc-pvdz-accd-6-6"),
        ),
        "gly5" => ("tests/data/gly5.xyz", ("cc-pvdz", "cc-pvdz-jkfit")),
        other => panic!("FB_PROBE_SYSTEM {other}: znh2, zngly2 or gly5"),
    };
    let text = std::fs::read_to_string(format!("{root}/{path}")).expect("the xyz file");
    let m = fb_io::xyz::parse_xyz(&text, 0, 1).expect("an XYZ");
    (name, m, names)
}

/// The largest relative difference of `b` from `a`.
fn rel(a: &[f64], b: &[f64]) -> f64 {
    let big = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    a.iter()
        .zip(b)
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
        / big
}

/// One launch's line: the family, the split, the class, the aux atom
/// (`-1` for all), the cells and the time.
fn line(family: Family, split: &str, l: &Launch) {
    eprintln!(
        "launch {} {split:>8} <{},{},{}> atom {:>2} cells {:>8} {:.4} s",
        family.name(),
        l.l.0,
        l.l.1,
        l.l.2,
        l.atom,
        l.n_cell,
        l.secs
    );
}

/// The probe: for each family asked for, the whole pass and the budget's,
/// their totals, and the slowest launches re-timed under each split.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn deep_contractions_probe() {
    if std::env::var("FB_PROBE_SYSTEM").is_err() {
        eprintln!("skipped: a probe, run by hand with FB_PROBE_SYSTEM set (module docs)");
        return;
    }
    check_library().expect("the library is the bindings'");
    let ledger = ledger();
    let budget = ledger.budget("probe");
    let stream = Stream::new(0);
    let (name, m, names) = system();
    let here = Geometry::new(&budget, &stream, &m, names);
    let n_rec_max = here.aux_shells.iter().map(|s| s.rec.1 - s.rec.0).max();
    eprintln!(
        "system {name} {names:?}: {} atoms, n_ao {}, n_aux {}, aux records {}, deepest aux shell {n_rec_max:?}, deepest pair {:?}",
        here.n_atom,
        here.n_ao,
        here.n_aux,
        here.n_aux_rec,
        here.classes
            .iter()
            .flat_map(|c| c.pairs.iter().map(|p| p.rec.1 - p.rec.0))
            .max()
    );
    let families: Vec<Family> = std::env::var("FB_PROBE_FAMILIES")
        .unwrap_or_else(|_| "ssperi3,ssgeri3,ssxeri3,ssd2eri3".into())
        .split(',')
        .map(|f| match f {
            "ssperi3" => Family::Ssperi3,
            "ssgeri3" => Family::Ssgeri3,
            "ssxeri3" => Family::Ssxeri3,
            "ssd2eri3" => Family::Ssd2eri3,
            other => panic!("family {other}"),
        })
        .collect();
    let top: usize = std::env::var("FB_PROBE_TOP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let (n_ao, n_aux, n_atom) = (here.n_ao, here.n_aux, here.n_atom);
    let widest = here
        .classes
        .iter()
        .map(|c| c.pairs.len() * ((2 * c.l.0 + 1) * (2 * c.l.1 + 1)) as usize)
        .max()
        .unwrap();
    let max_blk = (0..n_atom as i32)
        .map(|a| {
            here.aux_shells
                .iter()
                .filter(|s| s.atom == a)
                .map(|s| (2 * s.l + 1) as usize)
                .sum::<usize>()
        })
        .max()
        .unwrap();
    let wants = |f: Family| families.contains(&f);
    let mut out = Out {
        gamma: if wants(Family::Ssgeri3) || wants(Family::Ssd2eri3) {
            device(&budget, &stream, &uniform(n_ao * n_ao * n_aux))
        } else {
            budget.device::<f64>(0, 1)
        },
        acc: budget.device::<f64>(0, 9 * n_atom * n_atom),
        eri3: budget.device::<f64>(
            0,
            if wants(Family::Ssperi3) {
                widest * n_aux
            } else {
                1
            },
        ),
        x: budget.device::<f64>(
            0,
            if wants(Family::Ssxeri3) {
                3 * n_ao * n_ao * max_blk
            } else {
                1
            },
        ),
    };
    for family in families {
        let t = Instant::now();
        let whole = here.pass(&stream, family, Split::Whole, &mut out);
        let whole_acc = host(&budget, &stream, &out.acc);
        let wall = t.elapsed().as_secs_f64();
        let budgeted = here.pass(&stream, family, Split::Budget(family.target()), &mut out);
        let budget_acc = host(&budget, &stream, &out.acc);
        let sum = |v: &[Launch]| v.iter().map(|l| l.secs).sum::<f64>();
        let exact = matches!(family, Family::Ssgeri3 | Family::Ssd2eri3);
        eprintln!(
            "family {} launches {} whole {:.3} s (wall {wall:.1} s) budget {:.3} s{}",
            family.name(),
            whole.len(),
            sum(&whole),
            sum(&budgeted),
            if exact {
                format!(" agreement {:.1e}", rel(&whole_acc, &budget_acc))
            } else {
                " (time only)".into()
            }
        );
        // With FB_PROBE_FLOOR set, the whole pass again and the aux split's:
        // the atomics' own order noise, against which the splits' agreement
        // is read.
        if exact && std::env::var("FB_PROBE_FLOOR").is_ok() {
            let _ = here.pass(&stream, family, Split::Whole, &mut out);
            let again = host(&budget, &stream, &out.acc);
            let _ = here.pass(&stream, family, Split::Aux, &mut out);
            let aux = host(&budget, &stream, &out.acc);
            eprintln!(
                "floor {} whole again {:.1e} aux split {:.1e} largest {:.3e}",
                family.name(),
                rel(&whole_acc, &again),
                rel(&whole_acc, &aux),
                whole_acc.iter().fold(0.0f64, |m, x| m.max(x.abs()))
            );
        }
        // With FB_PROBE_ALL set, every launch whole and under the budget.
        if std::env::var("FB_PROBE_ALL").is_ok() {
            for (w, b) in whole.iter().zip(&budgeted) {
                line(family, "whole", w);
                line(family, "budget", b);
            }
        }
        // The budget pass's own slowest launches, beside their whole time.
        let mut slow: Vec<usize> = (0..budgeted.len()).collect();
        slow.sort_by(|&a, &b| budgeted[b].secs.total_cmp(&budgeted[a].secs));
        for &i in slow.iter().take(top) {
            line(family, "budget*", &budgeted[i]);
            line(family, "whole*", &whole[i]);
        }
        let mut order: Vec<usize> = (0..whole.len()).collect();
        order.sort_by(|&a, &b| whole[b].secs.total_cmp(&whole[a].secs));
        for &i in order.iter().take(top) {
            let w = &whole[i];
            line(family, "whole", w);
            line(family, "budget", &budgeted[i]);
            let class = here.classes.iter().find(|c| c.l == (w.l.0, w.l.1)).unwrap();
            let atom = (w.atom >= 0).then_some(w.atom);
            for (label, split) in [("aux", Split::Aux), ("aux+bra", Split::AuxBra)] {
                if let Some(l) = here.launch(&stream, family, class, w.l.2, atom, split, &mut out) {
                    line(family, label, &l);
                }
            }
        }
    }
}
