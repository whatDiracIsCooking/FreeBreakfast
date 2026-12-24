//! The triples residual's one-index terms and hole–hole ladder (#6248), the
//! two that read other triples through one or two occupied sums
//! (`notes/equations.md`). For a triple ijk, `S` applied and `Π` not:
//!
//! - [`fock_term`]: `Σ_d A_ad t_ijk^dbc − Σ_l G_li t_ljk^abc`, and the same of
//!   the other two (virtual, occupied) pairs;
//! - [`hh_term`]: `Σ_lm W_lm,ij t_lmk^abc`, and the same of jk and of ik;
//! - [`term`]: their sum, each other triple carried into this one's space
//!   once for both.
//!
//! `notes/pairs_coupling.md` is the account.

use std::collections::BTreeMap;

use contracts::debug_requires;
use fb_core::{eq, lt};
use fb_dlpno_ccsd::dress::{FockBlocks, swapped};
use fb_dlpno_ccsd::linalg::{add, matmul};
use fb_dlpno_ccsd::r2_fock::FockParts;

use crate::blocks::TripleBlocks;
use crate::overlaps::{Doubles, Overlaps, Target, carried};

/// What every triple's terms read of one iteration.
#[derive(Clone, Copy, Debug)]
pub struct Iterate<'a> {
    /// Per triple, `t_ijk^abc` in its own space, i ≤ j ≤ k.
    pub t3: &'a [Vec<f64>],
    /// Per kept pair, `r2_fock::parts` of its dressed blocks and doubles.
    pub parts: &'a [FockParts],
    /// `r2_fock::hole_fock` of them, `n_lmo × n_lmo`.
    pub hole: &'a [f64],
    /// An off-diagonal `G_li`, or a `W_lm,ij`, below it is skipped.
    pub f_cut: f64,
}

/// The coefficient of each `t_lmn^abc` a triple reads, by the triple that
/// stores it and the order `[l, m, n]` of its orbitals.
type Coefficients = BTreeMap<usize, BTreeMap<[usize; 3], f64>>;

/// `A_ad` in triple `t`'s space, at `a + n d`: `F̃_ad` less every pair's share
/// (`FockParts::particle`), the pairs of two orbitals of the triple's list.
#[debug_requires(eq!(f_vv.len(), to.len().pow(2)), "f_vv is over to's orbitals")]
#[debug_requires(eq!(parts.len(), overlaps.bases.pairs.len()), "each pair has its parts")]
fn particle_fock(
    overlaps: &Overlaps<'_>,
    t: usize,
    to: &Target,
    f_vv: &[f64],
    parts: &[FockParts],
) -> Vec<f64> {
    let (list, bases) = (&overlaps.occ[t], overlaps.bases);
    let mut a = f_vv.to_vec();
    for (at, &k) in list.iter().enumerate() {
        for (p, _) in list[at..].iter().filter_map(|&l| bases.find(k, l)) {
            let s = to.overlap(&bases.pair[p]);
            let map = Some((s.as_slice(), to.len()));
            let share = carried(&parts[p].particle, [bases.pair[p].len(); 2], [map; 2]);
            add(&mut a, -1.0, &share);
        }
    }
    a
}

/// `W_lm,ij` of a triple's ends `[i, j]` (each 0, 1 or 2), at `l + n_occ m`
/// over its list, from its dressed `blocks` and the `doubles` in its space:
/// `(li|mj)~ + Σ_de t_ij^de (ld|me)`.
#[debug_requires(lt!(ends[0], 3) && lt!(ends[1], 3), "each is one of a triple's ends")]
#[debug_requires(eq!([doubles.n, doubles.no], [blocks.n, blocks.occ.len()]), "the doubles are the triple's")]
#[must_use]
pub fn hole_ladder(blocks: &TripleBlocks, doubles: &Doubles, ends: [usize; 2]) -> Vec<f64> {
    let (naux, n, no) = (blocks.naux(), blocks.n, blocks.occ.len());
    let (oo, rows) = ((naux, no), (naux * n, no));
    let [b_i, b_j] = ends.map(|e| &blocks.oo[naux * no * e..][..naux * no]);
    let mut w = matmul(b_i, oo, true, b_j, oo, false);
    let t = doubles.pair(blocks.ends[ends[0]], blocks.ends[ends[1]]);
    // Y^K_le = Σ_d B^K_ld t_ij^de, then Σ_Ke Y^K_le B^K_me.
    let ov = swapped(&blocks.ov, naux, n);
    let y = matmul(&ov, (naux * no, n), false, t, (n, n), false);
    let y = swapped(&y, naux, no);
    add(
        &mut w,
        1.0,
        &matmul(&y, rows, true, &blocks.ov, rows, false),
    );
    w
}

/// Adds `value` to the coefficient of `t_lmn`; nothing for a triple that is
/// not kept, whose amplitude is zero.
fn count(overlaps: &Overlaps<'_>, all: &mut Coefficients, lmos: [usize; 3], value: f64) {
    if let Some((u, _)) = overlaps.triples.find(lmos) {
        *all.entry(u).or_default().entry(lmos).or_default() += value;
    }
}

/// The coefficients `−G_li` of triple `t`, `f_oo` its `F̃_le`.
#[debug_requires(eq!(f_oo.len(), 3 * overlaps.occ[t].len()), "f_oo has a column per end")]
#[debug_requires(eq!(x.hole.len(), overlaps.bases.n_lmo.pow(2)), "hole is n_lmo × n_lmo")]
fn fock_coefficients(
    overlaps: &Overlaps<'_>,
    t: usize,
    f_oo: &[f64],
    x: &Iterate<'_>,
    all: &mut Coefficients,
) {
    let (list, own) = (&overlaps.occ[t], overlaps.triples.triples[t].lmos);
    for (e, &i) in own.iter().enumerate() {
        let column = &x.hole[overlaps.bases.n_lmo * i..];
        for (&l, f) in list.iter().zip(&f_oo[list.len() * e..]) {
            let g = f + column[l];
            if l == i || g.abs() >= x.f_cut {
                let mut lmos = own;
                lmos[e] = l;
                count(overlaps, all, lmos, -g);
            }
        }
    }
}

/// The coefficients `W_lm,ij` of triple `t`.
fn hh_coefficients(
    overlaps: &Overlaps<'_>,
    t: usize,
    blocks: &TripleBlocks,
    doubles: &Doubles,
    f_cut: f64,
    all: &mut Coefficients,
) {
    let (list, own) = (&overlaps.occ[t], overlaps.triples.triples[t].lmos);
    for [e, f] in [[0, 1], [1, 2], [0, 2]] {
        let w = hole_ladder(blocks, doubles, [e, f]);
        for (at, &w) in w.iter().enumerate().filter(|(_, w)| w.abs() >= f_cut) {
            let mut lmos = own;
            lmos[e] = list[at % list.len()];
            lmos[f] = list[at / list.len()];
            count(overlaps, all, lmos, w);
        }
    }
}

/// `Σ c_lmn t_lmn^abc` in `to`'s space, triple `t`'s. The orders of one
/// stored triple are summed in its own space, so that it is carried once.
fn summed(
    overlaps: &Overlaps<'_>,
    t: usize,
    to: &Target,
    all: &Coefficients,
    t3: &[Vec<f64>],
) -> Vec<f64> {
    let mut out = vec![0.0; to.len().pow(3)];
    for (&u, orders) in all {
        let space = &overlaps.spaces[u];
        let mut x = vec![0.0; space.len().pow(3)];
        for (&lmos, &c) in orders {
            if let Some((_, t_lmn)) = overlaps.ordered(t3, lmos) {
                add(&mut x, c, &t_lmn);
            }
        }
        if u != t {
            let s = to.overlap(space);
            let map = Some((s.as_slice(), to.len()));
            x = carried(&x, [space.len(); 3], [map; 3]);
        }
        add(&mut out, 1.0, &x);
    }
    out
}

/// `Σ_d A_ad t^dbc + Σ_d A_bd t^adc + Σ_d A_cd t^abd` of triple `t`.
fn particle_part(
    overlaps: &Overlaps<'_>,
    t: usize,
    to: &Target,
    f_vv: &[f64],
    x: &Iterate<'_>,
) -> Vec<f64> {
    let n = to.len();
    let a = particle_fock(overlaps, t, to, f_vv, x.parts);
    let mut out = vec![0.0; n.pow(3)];
    for index in 0..3 {
        let mut maps = [None; 3];
        maps[index] = Some((a.as_slice(), n));
        add(&mut out, 1.0, &carried(&x.t3[t], [n; 3], maps));
    }
    out
}

/// The term `fock` of triple `t` at `a + n (b + n c)`, `S` applied and `Π`
/// not. `to` is the triple's own target, `fock` its dressed Fock blocks.
#[debug_requires(eq!(x.t3.len(), overlaps.triples.len()), "each triple has its amplitudes")]
#[must_use]
pub fn fock_term(
    overlaps: &Overlaps<'_>,
    t: usize,
    to: &Target,
    fock: &FockBlocks,
    x: &Iterate<'_>,
) -> Vec<f64> {
    let mut all = Coefficients::new();
    fock_coefficients(overlaps, t, &fock.oo, x, &mut all);
    let mut out = summed(overlaps, t, to, &all, x.t3);
    add(&mut out, 1.0, &particle_part(overlaps, t, to, &fock.vv, x));
    out
}

/// The term `hh` of triple `t`, laid out as [`fock_term`], from its dressed
/// `blocks` and the `doubles` of its list in its space.
#[debug_requires(eq!(x.t3.len(), overlaps.triples.len()), "each triple has its amplitudes")]
#[must_use]
pub fn hh_term(
    overlaps: &Overlaps<'_>,
    t: usize,
    to: &Target,
    blocks: &TripleBlocks,
    doubles: &Doubles,
    x: &Iterate<'_>,
) -> Vec<f64> {
    let mut all = Coefficients::new();
    hh_coefficients(overlaps, t, blocks, doubles, x.f_cut, &mut all);
    summed(overlaps, t, to, &all, x.t3)
}

/// [`fock_term`]` + `[`hh_term`], each other triple carried once.
#[debug_requires(eq!(x.t3.len(), overlaps.triples.len()), "each triple has its amplitudes")]
#[must_use]
pub fn term(
    overlaps: &Overlaps<'_>,
    t: usize,
    to: &Target,
    blocks: &TripleBlocks,
    fock: &FockBlocks,
    doubles: &Doubles,
    x: &Iterate<'_>,
) -> Vec<f64> {
    let mut all = Coefficients::new();
    fock_coefficients(overlaps, t, &fock.oo, x, &mut all);
    hh_coefficients(overlaps, t, blocks, doubles, x.f_cut, &mut all);
    let mut out = summed(overlaps, t, to, &all, x.t3);
    add(&mut out, 1.0, &particle_part(overlaps, t, to, &fock.vv, x));
    out
}
