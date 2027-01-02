//! One aux atom's uncontracted derivative integrals, `X = (∇_k m n|P)`, by
//! `fb-integrals-sys`' public bindings.
//!
//! Copied at 085a813ff from `fb-integrals`, whose own are private, and cut
//! to one GPU and every row: the bra records and their screen from
//! `integrals/gpu/src/records.rs`, the aux records from
//! `df_eri/builder.rs` (`upload_aux`), the sub-cells from `df_eri/split.rs`,
//! the launches from `df_eri/jk_derivative/blocks.rs` (`derivative_block`).

use std::cmp::Reverse;
use std::ops::Range;

use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedBuf, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSliceMut, Stream, part_mut};
use fb_integrals::df_eri::{ClassDim, EriDims, for_each_pair};
use fb_integrals_sys::{
    FB_THREE_CENTER_AUX_FIELDS, FB_THREE_CENTER_DERIVATIVE_CELL_FIELDS,
    FB_THREE_CENTER_DERIVATIVE_CELL_TARGET, RECORD_F64_FIELDS, RECORD_I32_FIELDS, ao_offset_at,
    bra_at, centre_at, ket_at, mmd_records, rank_at, rec_begin_at, record_bound, shells_len,
    tables_len, three_center_derivative_class, three_center_derivative_stack,
};

const AUX_FIELDS: usize = FB_THREE_CENTER_AUX_FIELDS as usize;
const CELL_FIELDS: usize = FB_THREE_CENTER_DERIVATIVE_CELL_FIELDS as usize;
const CELL_TARGET: usize = FB_THREE_CENTER_DERIVATIVE_CELL_TARGET as usize;

/// A class's tables, records and bounds.
struct ClassSpans {
    tables: Span<i32>,
    h_tables: Span<i32>,
    floats: Span<f64>,
    ints: Span<i32>,
    bounds: Span<f64>,
    h_bounds: Span<f64>,
}

/// The records' scratch.
pub struct RecordSpans {
    shells: [Span<f64>; 2],
    aux: [Span<f64>; 2],
    classes: Vec<ClassSpans>,
}

impl RecordSpans {
    pub fn new(d: &EriDims, device: &mut Layout, pinned: &mut Layout) -> RecordSpans {
        let shells = shells_len(d.n_shell, d.n_prim);
        let aux = AUX_FIELDS * d.n_aux_prim;
        RecordSpans {
            shells: [device.span(shells), pinned.span(shells)],
            aux: [device.span(aux), pinned.span(aux)],
            classes: (d.classes.iter())
                .map(|c| ClassSpans {
                    tables: device.span(tables_len(d.n_shell, c.n_pair)),
                    h_tables: pinned.span(tables_len(d.n_shell, c.n_pair)),
                    floats: device.span(RECORD_F64_FIELDS * c.n_rec),
                    ints: device.span(RECORD_I32_FIELDS * c.n_rec),
                    bounds: device.span(c.n_rec),
                    h_bounds: pinned.span(c.n_rec),
                })
                .collect(),
        }
    }
}

/// The bra and aux records on gpu0, and the shell pairs the screen kept.
pub struct Records<'s> {
    classes: Vec<ClassDim>,
    floats: Vec<DeviceScratch<'s, f64>>,
    aux: DeviceScratch<'s, f64>,
    n_aux_rec: usize,
    /// Each aux shell's first record, and one past the last shell's.
    aux_rec: Vec<i32>,
    /// Each class's kept pairs: the record range, the two shells' first
    /// spherical functions.
    kept: Vec<Vec<[i32; 4]>>,
    /// Each class's bra records over its kept pairs.
    work: Vec<usize>,
}

fn int(n: usize) -> i32 {
    i32::try_from(n).expect("a count of the kernels' is an i32")
}

/// What carries a pair's Cartesian bound to its spherical functions.
fn spherical_factor(c: &ClassDim) -> f64 {
    let rows = |l: i32| {
        let h = SolidHarmonics::new(l);
        (0..h.nsph())
            .map(|m| h.column(m).iter().map(|t| t.c.abs()).collect::<Vec<f64>>())
            .collect::<Vec<_>>()
    };
    let sums = rows(c.la)
        .iter()
        .map(|r| r.iter().sum())
        .fold(0.0, f64::max);
    let largest = rows(c.lb).into_iter().flatten().fold(0.0, f64::max);
    sums * largest
}

impl<'s> Records<'s> {
    /// The records formed on `stream`, and the pairs kept at `threshold`.
    pub fn form(
        d: &EriDims,
        (basis, aux): (&BasisSet, &BasisSet),
        threshold: f64,
        stream: &Stream,
        lease: &'s Lease<'_>,
        spans: RecordSpans,
    ) -> Result<Records<'s>> {
        let (n_shell, n_prim) = (d.n_shell, d.n_prim);
        let [shells, h_shells] = spans.shells;
        let mut shells = lease.device(0, shells);
        let mut h_shells = lease.pinned(0, h_shells);
        let mut at = 0;
        for (s, shell) in basis.shells().iter().enumerate() {
            let c = shell.center();
            for p in shell.primitives() {
                h_shells[at] = p.exponent;
                h_shells[n_prim + at] = p.coefficient;
                at += 1;
            }
            for (axis, x) in [c.x, c.y, c.z].into_iter().enumerate() {
                h_shells[centre_at(n_shell, n_prim, axis) + s] = x;
            }
        }
        let h_shells = stream.upload(&mut shells, h_shells)?;

        let [aux_dev, h_aux] = spans.aux;
        let mut aux_dev = lease.device(0, aux_dev);
        let mut h_aux = lease.pinned(0, h_aux);
        let (mut aux_rec, mut r) = (vec![0], 0);
        for shell in aux.shells() {
            let c = shell.center();
            for p in shell.primitives() {
                let weight = p.coefficient * (std::f64::consts::PI / p.exponent).powf(1.5);
                for (f, v) in [c.x, c.y, c.z, p.exponent, weight].into_iter().enumerate() {
                    h_aux[f * d.n_aux_prim + r] = v;
                }
                r += 1;
            }
            aux_rec.push(int(r));
        }
        let h_aux = stream.upload(&mut aux_dev, h_aux)?;

        let (mut tables, mut floats, mut ints) = (Vec::new(), Vec::new(), Vec::new());
        let (mut table_devs, mut bounds) = (Vec::new(), Vec::new());
        for c in spans.classes {
            tables.push(lease.pinned(0, c.h_tables));
            table_devs.push(lease.device(0, c.tables));
            floats.push(lease.device(0, c.floats));
            ints.push(lease.device(0, c.ints));
            bounds.push((lease.device(0, c.bounds), lease.pinned(0, c.h_bounds)));
        }
        let pairs = pair_tables(d, basis, &mut tables);
        let mut flights = Vec::new();
        for (c, t) in tables.into_iter().enumerate() {
            let class = &d.classes[c];
            flights.push(mmd_records(
                stream,
                (n_shell, n_prim),
                &shells,
                (class.n_pair, class.n_rec),
                t,
                &mut table_devs[c],
                &mut floats[c],
                &mut ints[c],
            )?);
        }
        let mut kept = pairs;
        if threshold > 0.0 {
            for (c, (mut bound, h_bound)) in bounds.into_iter().enumerate() {
                let class = &d.classes[c];
                record_bound(
                    stream,
                    (class.la, class.lb),
                    class.n_rec,
                    &floats[c],
                    &mut bound,
                )?;
                let bound = stream.download(h_bound, &bound)?.sync()?;
                let factor = spherical_factor(class);
                kept[c].retain(|p| {
                    let sum: f64 = bound[p[0] as usize..p[1] as usize].iter().sum();
                    !(sum * factor < threshold)
                });
            }
        }
        stream.sync()?;
        drop((h_shells.sync()?, h_aux.sync()?));
        for flight in flights {
            drop(flight.sync()?);
        }
        let work = (kept.iter())
            .map(|ps| ps.iter().map(|p| (p[1] - p[0]) as usize).sum())
            .collect();
        Ok(Records {
            classes: d.classes.clone(),
            floats,
            aux: aux_dev,
            n_aux_rec: d.n_aux_prim,
            aux_rec,
            kept,
            work,
        })
    }

    /// The launches of `shells`, `(class, aux momentum, sub-cells)`.
    fn launches(&self, aux: &BasisSet, shells: &Range<usize>) -> Vec<(usize, i32, usize)> {
        let most = (shells.clone())
            .map(|s| aux.shells()[s].angular_momentum())
            .max()
            .unwrap_or(-1);
        let mut out = Vec::new();
        for (c, kept) in self.kept.iter().enumerate() {
            for lp in 0..=most {
                let (split, of_l) = self.split(aux, shells, c, lp);
                let cells: usize = (of_l.iter())
                    .flat_map(|&s| {
                        let n_aux = self.aux_records(s).len();
                        (kept.iter()).map(move |p| split.count((p[1] - p[0]) as usize, n_aux))
                    })
                    .sum();
                if cells > 0 {
                    out.push((c, lp, cells));
                }
            }
        }
        out
    }

    fn aux_records(&self, shell: usize) -> Range<i32> {
        self.aux_rec[shell]..self.aux_rec[shell + 1]
    }

    /// Class `c`'s split against the shells of momentum `lp`, and those.
    fn split(
        &self,
        aux: &BasisSet,
        shells: &Range<usize>,
        c: usize,
        lp: i32,
    ) -> (Split, Vec<usize>) {
        let of_l: Vec<usize> = (shells.clone())
            .filter(|&s| aux.shells()[s].angular_momentum() == lp)
            .collect();
        let n: usize = of_l.iter().map(|&s| self.aux_records(s).len()).sum();
        let w = (self.work[c] * n).div_ceil(CELL_TARGET).max(1);
        (Split { w }, of_l)
    }

    /// The most cells of a launch over `atoms`' blocks, in `i32`s, and a
    /// block's cells' bytes.
    pub fn cells(&self, aux: &BasisSet, atoms: &[Atom]) -> (usize, usize) {
        let (mut most, mut bytes) = (0, 0);
        for atom in atoms {
            let launches = self.launches(aux, &atom.shells);
            let mut l = Layout::new();
            for &(_, _, n) in &launches {
                let _ = l.span::<i32>(CELL_FIELDS * n);
                most = most.max(CELL_FIELDS * n);
            }
            bytes = bytes.max(l.bytes());
        }
        (most, bytes)
    }

    /// X of `atom`'s functions, `3 n_ao² nb` at `P + nb (n + n_ao (m +
    /// n_ao k))`, the derivative on m's centre, a dropped pair's zero; the
    /// kernels' count.
    pub fn block(
        &self,
        stream: &Stream,
        (d, aux): (&EriDims, &BasisSet),
        atom: &Atom,
        pinned: &mut PinnedBuf<u8>,
        cells_dev: &mut impl DeviceSliceMut<i32>,
        x: &mut impl DeviceSliceMut<f64>,
    ) -> Result<usize> {
        let (n, nb) = (d.n_ao, atom.funcs.len());
        let mut x = part_mut(x, 0, 3 * n * n * nb);
        stream.zero(&mut x)?;
        let mut layout = Layout::new();
        let mut order = (self.launches(aux, &atom.shells).into_iter())
            .map(|(c, lp, cells)| {
                let class = &self.classes[c];
                let stack =
                    three_center_derivative_stack(stream.physical(), (class.la, class.lb, lp))?;
                let span: Span<i32> = layout.span(CELL_FIELDS * cells);
                Ok((stack, (c, lp, cells), span))
            })
            .collect::<Result<Vec<_>>>()?;
        order.sort_by_key(|&(stack, ..)| Reverse(stack));
        let kernels = order.len();
        let mut flights = Vec::new();
        for (_, (c, lp, n_cell), span) in order {
            let class = &self.classes[c];
            let mut h = pinned.tenant(&span);
            let (split, of_l) = self.split(aux, &atom.shells, c, lp);
            let mut at = 0;
            for pair in &self.kept[c] {
                for &s in &of_l {
                    let first = int(aux.ao_offset_sphe(s as u32) as usize - atom.funcs.start);
                    for (b, a) in split.cut(pair[0]..pair[1], self.aux_records(s)) {
                        let fields = [b.start, b.end, a.start, a.end, pair[2], pair[3], first];
                        for (f, v) in fields.into_iter().enumerate() {
                            h[f * n_cell + at] = v;
                        }
                        at += 1;
                    }
                }
            }
            assert_eq!(at, n_cell, "the launch's sub-cells are its count");
            flights.push(three_center_derivative_class(
                stream,
                (class.la, class.lb, lp),
                class.n_rec,
                &self.floats[c],
                self.n_aux_rec,
                &self.aux,
                n_cell,
                h,
                cells_dev,
                (n, nb, 0..n),
                &mut x,
            )?);
        }
        for flight in flights {
            drop(flight.sync()?);
        }
        Ok(kernels)
    }
}

/// Each class's records tables written, and its pairs as the cells read
/// them.
fn pair_tables(
    d: &EriDims,
    basis: &BasisSet,
    tables: &mut [PinnedScratch<'_, i32>],
) -> Vec<Vec<[i32; 4]>> {
    let n_shell = d.n_shell;
    let mut rank_of_l = [0i32; 8];
    let mut ranks = Vec::new();
    for shell in basis.shells() {
        let rank = &mut rank_of_l[shell.angular_momentum() as usize];
        ranks.push(*rank);
        *rank += 1;
    }
    for t in tables.iter_mut() {
        let mut p = 0;
        t[0] = 0;
        for (s, (id, shell)) in (0u32..).zip(basis.shells()).enumerate() {
            p += shell.nprimitives() as i32;
            t[s + 1] = p;
            t[ao_offset_at(n_shell) + s] = int(basis.ao_offset_cart(id) as usize);
            t[rank_at(n_shell) + s] = ranks[s];
        }
        t[rec_begin_at(n_shell)] = 0;
    }
    let mut pairs: Vec<Vec<[i32; 4]>> = d.classes.iter().map(|_| Vec::new()).collect();
    let base = rec_begin_at(n_shell);
    for_each_pair(basis, |la, lb, bra, ket| {
        let c = (d.classes.iter())
            .position(|c| (c.la, c.lb) == (la, lb))
            .expect("every pair's class was counted");
        let (k, n, t) = (pairs[c].len(), d.classes[c].n_pair, &mut tables[c]);
        let prims = |s: u32| basis.shells()[s as usize].nprimitives() as i32;
        let (from, to) = (t[base + k], t[base + k] + prims(bra) * prims(ket));
        t[base + k + 1] = to;
        t[bra_at(n_shell, n) + k] = bra as i32;
        t[ket_at(n_shell, n) + k] = ket as i32;
        let offset = |s: u32| int(basis.ao_offset_sphe(s) as usize);
        pairs[c].push([from, to, offset(bra), offset(ket)]);
    });
    pairs
}

/// An atom's shells and spherical functions in a basis.
#[derive(Clone, Debug)]
pub struct Atom {
    pub shells: Range<usize>,
    pub funcs: Range<usize>,
}

pub fn atoms(basis: &BasisSet) -> Vec<Atom> {
    let mut at = 0;
    (0..basis.natoms())
        .map(|a| {
            let first = basis.atom_shell_offset(a) as usize;
            let shells = first..first + basis.atom_shell_count(a) as usize;
            let n: usize = (shells.clone())
                .map(|s| (2 * basis.shells()[s].angular_momentum() + 1) as usize)
                .sum();
            at += n;
            Atom {
                shells,
                funcs: at - n..at,
            }
        })
        .collect()
}

/// A launch's split of its deep cells: `w` record products a sub-cell.
#[derive(Clone, Copy)]
struct Split {
    w: usize,
}

impl Split {
    fn ways(self, n_bra: usize, n_aux: usize) -> (usize, usize) {
        let x = n_bra * n_aux;
        if x <= self.w {
            return (1, 1);
        }
        let k_a = x.div_ceil(self.w).min(n_aux);
        let k_b = (n_bra * n_aux.div_ceil(k_a)).div_ceil(self.w).min(n_bra);
        (k_a, k_b)
    }

    fn count(self, n_bra: usize, n_aux: usize) -> usize {
        let (k_a, k_b) = self.ways(n_bra, n_aux);
        k_a * k_b
    }

    fn cut(
        self,
        bra: Range<i32>,
        aux: Range<i32>,
    ) -> impl Iterator<Item = (Range<i32>, Range<i32>)> {
        let (k_a, k_b) = self.ways(bra.len(), aux.len());
        let near = |r: &Range<i32>, k: usize, i: usize| {
            let at = |j: usize| r.start + int(r.len() * j / k);
            at(i)..at(i + 1)
        };
        (0..k_b).flat_map(move |i| {
            let (b, aux) = (near(&bra, k_b, i), aux.clone());
            (0..k_a).map(move |j| (b.clone(), near(&aux, k_a, j)))
        })
    }
}
