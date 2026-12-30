//! The dimensions the manager is sized from, counted by a walk over the
//! shells that builds no array.

use fb_basis::BasisSet;
use fb_core::primitives::triangle_len;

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

impl ClassDim {
    /// A pair's spherical columns.
    #[must_use]
    pub fn sph(&self) -> usize {
        n_sph_of(self.la) * n_sph_of(self.lb)
    }
}

/// The spherical functions of a shell of momentum `l`.
fn n_sph_of(l: i32) -> usize {
    (2 * l + 1).unsigned_abs() as usize
}

/// Holds the dimensions of an orbital basis and its aux basis: every length
/// the manager's arrays need, counted and built by none of it.
///
/// The orbital basis's counts are here too, so the manager is sized from
/// this alone; a reader that holds it beside other counts reads `n_ao` from
/// it rather than counting again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EriDims {
    /// Spherical AOs.
    pub n_ao: usize,
    /// Orbital shells.
    pub n_shell: usize,
    /// Orbital primitives.
    pub n_prim: usize,
    /// Orbital shell pairs `i <= j`, unscreened.
    pub n_shell_pair: usize,
    /// The spherical pair columns of the packed pair layout, unscreened:
    /// the bound B is budgeted at.
    pub n_col: usize,
    /// The shell-pair classes, `(la, lb)` ascending.
    pub classes: Vec<ClassDim>,
    /// Spherical aux functions; 0 with no aux basis.
    pub n_aux: usize,
    /// Aux shells.
    pub n_aux_shell: usize,
    /// Aux primitives: the aux records.
    pub n_aux_prim: usize,
    /// The aux shells of each momentum.
    pub aux_shells_of_l: Vec<usize>,
}

impl EriDims {
    /// Count the dimensions of `basis` and `aux`, building no array.
    #[must_use]
    pub fn count(basis: &BasisSet, aux: Option<&BasisSet>) -> EriDims {
        let classes = count_classes(basis);
        let mut aux_shells_of_l = Vec::new();
        for shell in aux.iter().flat_map(|a| a.shells()) {
            let l = shell.angular_momentum().unsigned_abs() as usize;
            if aux_shells_of_l.len() <= l {
                #[expect(
                    clippy::disallowed_methods,
                    reason = "setup, the unbudgeted host phase: one count per angular momentum"
                )]
                aux_shells_of_l.resize(l + 1, 0);
            }
            aux_shells_of_l[l] += 1;
        }
        let prims =
            |b: &BasisSet| -> usize { b.shells().iter().map(|s| s.nprimitives() as usize).sum() };
        let n_shell = basis.nshells() as usize;
        EriDims {
            n_ao: basis.nao_sphe() as usize,
            n_shell,
            n_prim: prims(basis),
            n_shell_pair: triangle_len(n_shell),
            n_col: classes.iter().map(|c| c.n_pair * c.sph()).sum(),
            classes,
            n_aux: aux.map_or(0, |a| a.nao_sphe() as usize),
            n_aux_shell: aux.map_or(0, |a| a.nshells() as usize),
            n_aux_prim: aux.map_or(0, prims),
            aux_shells_of_l,
        }
    }
}

/// Calls `f(la, lb, bra, ket)` for every shell pair `i <= j` of `basis` in
/// the tree's sweep order, swapped when `i` has the higher momentum.
///
/// The pairs of one class come in the order its tables list them. The walk
/// builds nothing: setup counts with it, and a step writes its tables with
/// it straight into pinned scratch.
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
fn count_classes(basis: &BasisSet) -> Vec<ClassDim> {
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
