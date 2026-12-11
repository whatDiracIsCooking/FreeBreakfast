//! The shell-pair classes and their tables on the host, as
//! `fb_integrals_sys` takes them: each class's records tables
//! (`mmd_records`' layout) and pair table (`pass_tasks`' and
//! `conventional_eri_pass`'s).
//!
//! `for_each_pair`, `class_of`, the class count and the host half of
//! `BraRecords` (its pair walk, `pair_tables`) are copies of
//! `fb-integrals`' (`df_eri/dims.rs`, `records.rs`), kept private there:
//! the prototype copies them rather than widen the workspace's surface.
//! The records' device half (the shell table's upload, `mmd_records`, the
//! screen) is the device loop's.

use fb_basis::BasisSet;
use fb_integrals_sys::{
    FB_CONVENTIONAL_PAIR_FIELDS, ao_offset_at, bra_at, ket_at, rank_at, rec_begin_at, tables_len,
};

/// The fields of one shell pair in a pair table.
pub const PAIR_FIELDS: usize = FB_CONVENTIONAL_PAIR_FIELDS as usize;

/// One class of orbital shell pairs, counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassDim {
    /// The bra shells' momentum.
    pub la: i32,
    /// The ket shells', at least `la`.
    pub lb: i32,
    /// Its shell pairs.
    pub n_pair: usize,
    /// Its primitive pair records.
    pub n_rec: usize,
}

/// Every shell pair `i <= j` of `basis` in the tree's sweep order, swapped
/// when `i` has the higher momentum: `f(la, lb, bra, ket)`. The pairs of
/// one class come in the order its tables list them.
pub fn for_each_pair(basis: &BasisSet, mut f: impl FnMut(i32, i32, u32, u32)) {
    let shells = basis.shells();
    let n = basis.nshells();
    for i in 0..n {
        for j in i..n {
            let (li, lj) = (
                shells[i as usize].angular_momentum(),
                shells[j as usize].angular_momentum(),
            );
            if li > lj {
                f(lj, li, j, i);
            } else {
                f(li, lj, i, j);
            }
        }
    }
}

/// The classes of `basis`, counted: `(la, lb)` ascending.
pub fn count_classes(basis: &BasisSet) -> Vec<ClassDim> {
    let shells = basis.shells();
    let mut classes: Vec<ClassDim> = Vec::new();
    for_each_pair(basis, |la, lb, bra, ket| {
        let n_rec =
            (shells[bra as usize].nprimitives() * shells[ket as usize].nprimitives()) as usize;
        match classes.iter_mut().find(|c| c.la == la && c.lb == lb) {
            Some(c) => {
                c.n_pair += 1;
                c.n_rec += n_rec;
            }
            None => classes.push(ClassDim {
                la,
                lb,
                n_pair: 1,
                n_rec,
            }),
        }
    });
    classes.sort_by_key(|c| (c.la, c.lb));
    classes
}

/// The index of class `(la, lb)` in `classes`.
///
/// # Panics
/// If no class is `(la, lb)`.
pub fn class_of(classes: &[ClassDim], la: i32, lb: i32) -> usize {
    classes
        .iter()
        .position(|c| (c.la, c.lb) == (la, lb))
        .expect("every pair's class was counted")
}

/// The host half of `fb-integrals`' `BraRecords`: each class's first
/// pair, every pair's record prefix and diagonal flag, and each class's
/// records tables, as `mmd_records` takes them.
#[derive(Clone, Debug)]
pub struct BraRecords {
    /// Each class's first pair, in the classes' order.
    pub first_pair: Vec<usize>,
    /// Each class's record prefix, `n_pair + 1` entries at
    /// `first_pair[c] + c`.
    pub prefix: Vec<i32>,
    /// Whether each pair is a shell with itself, at `first_pair[c] + k`.
    pub diagonal: Vec<i32>,
    /// Each class's records tables, `tables_len(n_shell, n_pair)` long.
    pub tables: Vec<Vec<i32>>,
}

impl BraRecords {
    /// The tables of `basis`' `classes`, by one walk over its pairs.
    pub fn new(basis: &BasisSet, classes: &[ClassDim]) -> BraRecords {
        let n_shell = basis.nshells() as usize;
        let n_shell_pair: usize = classes.iter().map(|c| c.n_pair).sum();
        let mut tables: Vec<Vec<i32>> = classes
            .iter()
            .map(|c| vec![0; tables_len(n_shell, c.n_pair)])
            .collect();
        let mut prefix = vec![0; n_shell_pair + classes.len()];
        let mut diagonal = vec![0; n_shell_pair];
        let first_pair = pair_tables(basis, classes, &mut tables, (&mut prefix, &mut diagonal));
        BraRecords {
            first_pair,
            prefix,
            diagonal,
            tables,
        }
    }
}

/// Each class's records tables, written in `tables`, and every pair's
/// record prefix and diagonal flag, in one walk over the pairs. Returns
/// each class's first pair.
fn pair_tables(
    basis: &BasisSet,
    classes: &[ClassDim],
    tables: &mut [Vec<i32>],
    (prefix, diagonal): (&mut [i32], &mut [i32]),
) -> Vec<usize> {
    let n_shell = basis.nshells() as usize;
    let first_pair: Vec<usize> = classes
        .iter()
        .scan(0, |at, c| {
            let first = *at;
            *at += c.n_pair;
            Some(first)
        })
        .collect();
    let mut rank_of_l = [0i32; 8];
    for (c, t) in tables.iter_mut().enumerate() {
        let mut p = 0i32;
        t[0] = 0;
        for (s, shell) in basis.shells().iter().enumerate() {
            p += shell.nprimitives() as i32;
            t[s + 1] = p;
            t[ao_offset_at(n_shell) + s] = basis.ao_offset_cart(s as u32) as i32;
            if c == 0 {
                let l = shell.angular_momentum().unsigned_abs() as usize;
                t[rank_at(n_shell) + s] = rank_of_l[l];
                rank_of_l[l] += 1;
            }
        }
    }
    let ranks = rank_at(n_shell)..rec_begin_at(n_shell);
    for c in 1..tables.len() {
        let (head, tail) = tables.split_at_mut(c);
        tail[0][ranks.clone()].copy_from_slice(&head[0][ranks.clone()]);
    }
    let mut filled: Vec<usize> = classes.iter().map(|_| 0).collect();
    let mut records: Vec<i32> = classes.iter().map(|_| 0).collect();
    for c in 0..classes.len() {
        prefix[first_pair[c] + c] = 0;
    }
    for_each_pair(basis, |la, lb, bra, ket| {
        let c = class_of(classes, la, lb);
        let (k, n) = (filled[c], classes[c].n_pair);
        let t = &mut tables[c];
        let base = rec_begin_at(n_shell);
        t[base + k] = records[c];
        records[c] += (basis.shells()[bra as usize].nprimitives()
            * basis.shells()[ket as usize].nprimitives()) as i32;
        t[base + k + 1] = records[c];
        t[bra_at(n_shell, n) + k] = bra as i32;
        t[ket_at(n_shell, n) + k] = ket as i32;
        prefix[first_pair[c] + c + k + 1] = records[c];
        diagonal[first_pair[c] + k] = i32::from(bra == ket);
        filled[c] += 1;
    });
    first_pair
}

/// A basis's classes, their records tables, and each class's pair table
/// as `pass_tasks` and `conventional_eri_pass` take it: [`PAIR_FIELDS`]
/// fields of `n_pair`, field-major, each pair's record range among its
/// class's records and its two shells' first spherical AOs, the shell of
/// `la` first (`fb-integrals`' `gpu_build`).
#[derive(Clone, Debug)]
pub struct PairTables {
    /// The classes, `(la, lb)` ascending.
    pub classes: Vec<ClassDim>,
    /// Their records tables and prefixes.
    pub records: BraRecords,
    /// Each class's pair table.
    pub pairs: Vec<Vec<i32>>,
}

impl PairTables {
    /// The tables of `basis`.
    pub fn new(basis: &BasisSet) -> PairTables {
        let classes = count_classes(basis);
        let records = BraRecords::new(basis, &classes);
        let mut pairs: Vec<Vec<i32>> = classes
            .iter()
            .map(|c| vec![0; PAIR_FIELDS * c.n_pair])
            .collect();
        let mut filled = vec![0usize; classes.len()];
        for_each_pair(basis, |la, lb, bra, ket| {
            let c = class_of(&classes, la, lb);
            let (k, n) = (filled[c], classes[c].n_pair);
            let t = &mut pairs[c];
            let prefix = records.first_pair[c] + c + k;
            t[k] = records.prefix[prefix];
            t[n + k] = records.prefix[prefix + 1];
            t[2 * n + k] = basis.ao_offset_sphe(bra) as i32;
            t[3 * n + k] = basis.ao_offset_sphe(ket) as i32;
            filled[c] += 1;
        });
        PairTables {
            classes,
            records,
            pairs,
        }
    }

    /// The class pairs `(x, y)`, `x <= y`: the bra's class and the ket's.
    pub fn class_pairs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let n = self.classes.len();
        (0..n).flat_map(move |x| (x..n).map(move |y| (x, y)))
    }
}
