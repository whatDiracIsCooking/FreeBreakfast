//! The nuclear attraction's fourth derivative, `Σ M d⁴V/dR dR' dR'' dR'''`,
//! with `V_mn = -Σ_C Z_C <m|1/|r - R_C||n>`.
//!
//! McMurchie-Davidson, as `one_electron_d3`'s: the Hermite expansion
//! `E^(ij)_t` four orders up on each side, each axis's under all fifteen
//! of `fourth`'s kinds, against the Hermite Coulomb integrals `R_tuv` to
//! `la + lb + 4`.
//!
//! **Once per primitive pair.** The matrix is contracted into Hermite
//! space for each of the 126 fourth derivatives by the bra's and the
//! ket's centres, so a nucleus costs its `R_tuv` and 126 dot products
//! over `t + u + v <= la + lb + 4`.
//!
//! **Kept by atoms, then carried to the tensor.** A shell pair's 126
//! numbers at a nucleus are added to those of its bra's atom, its ket's
//! atom and that nucleus, `n_atom³ × 126` per rayon thread, summed at the
//! end. The operator moves with its nucleus and V is translationally
//! invariant, so `d/dC` is minus the bra's and the ket's derivatives
//! together: each triple of atoms carries its 126 numbers to the `9⁴`
//! entries over the bra's, the ket's and the nucleus's coordinates, one
//! coordinate at a time. That pass runs on rayon over the tensor's first
//! atom. Every pair counts, one-atom pairs included.

use std::f64::consts::PI;
use std::sync::Mutex;

use fb_basis::BasisSet;
use fb_integrals_host::v_potential_en::PointCharge;
use rayon::prelude::*;

use crate::fourth::{HITS, KINDS, TERMS, Term, every_kind, terms};
use crate::hermite::{hermite_coulomb, hermite_expansion};
use crate::shell::{cartesian_block, pairs, shells, symmetrized};

/// `Σ x r` over `t + u + v < d` of two `d³` cubes at `(t d + u) d + v`.
fn dot_below(x: &[f64], r: &[f64], d: usize) -> f64 {
    let mut sum = 0.0;
    for t in 0..d {
        for u in 0..d - t {
            let at = (t * d + u) * d;
            let n = d - t - u;
            sum += x[at..at + n]
                .iter()
                .zip(&r[at..at + n])
                .map(|(a, b)| a * b)
                .sum::<f64>();
        }
    }
    sum
}

/// `6⁴` and `9⁴`: the fourth derivatives over the bra's and the ket's
/// coordinates, and over the nucleus's as well.
const SIX: usize = 1296;
const NINE: usize = 6561;

/// One coordinate of `src` (`lead × 6 × trail`) carried from the bra's
/// and the ket's six to all nine into `dst` (`lead × 9 × trail`): the
/// nucleus's axis is minus the bra's and the ket's along it.
fn widen(src: &[f64], dst: &mut [f64], lead: usize, trail: usize) {
    for l in 0..lead {
        for x in 0..9 {
            let to = (l * 9 + x) * trail;
            if x < 6 {
                let from = (l * 6 + x) * trail;
                dst[to..to + trail].copy_from_slice(&src[from..from + trail]);
            } else {
                let bra = (l * 6 + x - 6) * trail;
                let ket = (l * 6 + x - 3) * trail;
                for t in 0..trail {
                    dst[to + t] = -(src[bra + t] + src[ket + t]);
                }
            }
        }
    }
}

/// The 126 fourth derivatives `mine` by the bra's and the ket's centres
/// at one nucleus, carried to all `9⁴` over the bra's, the ket's and the
/// nucleus's coordinates: `out[((x1 9 + x2) 9 + x3) 9 + x4]`.
fn all_nine(mine: &[f64], all: &[Term], out: &mut [f64; NINE], work: &mut [f64; NINE]) {
    for (term, &v) in all.iter().zip(mine) {
        for [x, y, z, t] in &term.places {
            work[((x * 6 + y) * 6 + z) * 6 + t] = v;
        }
    }
    widen(&work[..SIX], &mut out[..9 * 216], 1, 216);
    widen(&out[..9 * 216], &mut work[..81 * 36], 9, 36);
    widen(&work[..81 * 36], &mut out[..729 * 6], 81, 6);
    work[..729 * 6].copy_from_slice(&out[..729 * 6]);
    widen(&work[..729 * 6], out, 729, 1);
}

/// `Σ_mn M_mn d⁴V_mn/dR_Ak dR_Bl dR_Cm dR_Dn` over `basis` and the nuclei
/// `charges` (molecule order, one per atom of `basis`), `(3 n_atom)⁴`,
/// the four coordinates `3 atom + axis` in turn, for the spherical `m`,
/// `nao_sphe²` column-major (symmetrized first): the bra's, the ket's and
/// the nucleus's derivatives together.
#[must_use]
pub fn potential_fourth(basis: &BasisSet, charges: &[PointCharge], m: &[f64]) -> Vec<f64> {
    let sh = shells(basis);
    let ns = basis.nao_sphe() as usize;
    let m = symmetrized(m, ns, "m");
    let natoms = basis.natoms() as usize;
    assert_eq!(charges.len(), natoms, "one charge per atom");
    let n3 = 3 * natoms;
    let all = terms();
    let work = pairs(sh.len(), |_, _| true);
    // Per thread:
    // [((bra's atom n_atom + ket's atom) n_atom + nucleus) TERMS + term].
    let by_atoms: Vec<Mutex<Vec<f64>>> = (0..rayon::current_num_threads().max(1))
        .map(|_| Mutex::new(Vec::new()))
        .collect();
    work.par_iter().for_each(|&(a, b)| {
        let (sa, sb) = (&sh[a], &sh[b]);
        let (la, lb) = (sa.l, sb.l);
        let ncb = sb.ncart();
        let block = cartesian_block(&m, ns, sa, sb);
        // E four orders up on each side; R to la + lb + 4.
        let (ea_l, eb_l) = (la + 4, lb + 4);
        let d = ea_l + eb_l + 1;
        let db = eb_l + 1;
        let stride = (ea_l + 1) * db * d;
        let mut e = vec![0.0; 3 * stride];
        let lr = la + lb + 4;
        let dr = lr + 1;
        let cube = dr * dr * dr;
        let mut r = vec![0.0; cube];
        let mut rw = vec![0.0; cube * dr];
        // Each axis's expansion under each kind, to t = i + j + 4:
        // der[((q plane + i w + j) KINDS + kind) dr + t].
        let w = lb + 1;
        let plane = (la + 1) * w;
        let mut der = vec![0.0; 3 * plane * KINDS * dr];
        let mut x = vec![0.0; TERMS * cube];
        // Each nucleus's 126 fourth derivatives by the bra's and the
        // ket's centres.
        let mut nucleus = vec![0.0; TERMS * natoms];
        let weight = if a == b { 1.0 } else { 2.0 };
        let ab2: f64 = (0..3).map(|k| (sa.center[k] - sb.center[k]).powi(2)).sum();
        for &(xa, ca) in &sa.prims {
            for &(xb, cb) in &sb.prims {
                let p = xa + xb;
                let pc = [0, 1, 2].map(|k| (xa * sa.center[k] + xb * sb.center[k]) / p);
                let kab = (-xa * xb / p * ab2).exp();
                for k in 0..3 {
                    hermite_expansion(
                        ea_l,
                        eb_l,
                        p,
                        pc[k] - sa.center[k],
                        pc[k] - sb.center[k],
                        &mut e[k * stride..(k + 1) * stride],
                    );
                }
                for q in 0..3 {
                    for i in 0..=la {
                        for j in 0..=lb {
                            for t in 0..=i + j + 4 {
                                let ex = |i: usize, j: usize| e[q * stride + (i * db + j) * d + t];
                                let at = (q * plane + i * w + j) * KINDS;
                                let kinds = every_kind(xa, xb, i, j, &ex);
                                for (kind, v) in kinds.into_iter().enumerate() {
                                    der[(at + kind) * dr + t] = v;
                                }
                            }
                        }
                    }
                }
                // The matrix in Hermite space, once per fourth derivative:
                // what every nucleus's R meets.
                x.fill(0.0);
                for (ma, pa) in sa.powers.iter().enumerate() {
                    for (mb, pb) in sb.powers.iter().enumerate() {
                        let mv = block[ma * ncb + mb];
                        if mv == 0.0 {
                            continue;
                        }
                        for (term, out) in all.iter().zip(x.chunks_exact_mut(cube)) {
                            // One axis's factor and the last t it reaches.
                            let line = |q: usize| {
                                let kind = term.kinds[q];
                                let order = HITS[kind][0] + HITS[kind][1];
                                let at = ((q * plane + pa[q] * w + pb[q]) * KINDS + kind) * dr;
                                &der[at..=at + pa[q] + pb[q] + order]
                            };
                            let (fx, fy, fz) = (line(0), line(1), line(2));
                            for (t, &ft) in fx.iter().enumerate() {
                                if ft == 0.0 {
                                    continue;
                                }
                                for (u, &fu) in fy.iter().enumerate() {
                                    let wv = mv * ft * fu;
                                    if wv == 0.0 {
                                        continue;
                                    }
                                    let row = &mut out[(t * dr + u) * dr..];
                                    for (o, &fv) in row.iter_mut().zip(fz) {
                                        *o += wv * fv;
                                    }
                                }
                            }
                        }
                    }
                }
                for (charge, mine) in charges.iter().zip(nucleus.as_chunks_mut::<TERMS>().0) {
                    let rpc = [0, 1, 2].map(|k| pc[k] - charge.position[k]);
                    hermite_coulomb(lr, p, rpc, &mut r, &mut rw);
                    let pref = -charge.charge * 2.0 * PI / p * kab * ca * cb * weight;
                    for (o, xt) in mine.iter_mut().zip(x.chunks_exact(cube)) {
                        *o += pref * dot_below(xt, &r, dr);
                    }
                }
            }
        }
        let at = rayon::current_thread_index().unwrap_or(0) % by_atoms.len();
        let mut kept = by_atoms[at]
            .lock()
            .expect("no thread panicked with its numbers");
        if kept.is_empty() {
            kept.resize(natoms * natoms * natoms * TERMS, 0.0);
        }
        let from = (sa.atom * natoms + sb.atom) * natoms * TERMS;
        kept[from..from + natoms * TERMS]
            .iter_mut()
            .zip(&nucleus)
            .for_each(|(o, v)| *o += v);
    });
    let mut kept = vec![0.0; natoms * natoms * natoms * TERMS];
    for mine in by_atoms {
        let mine = mine
            .into_inner()
            .expect("no thread panicked with its numbers");
        kept.iter_mut().zip(&mine).for_each(|(o, x)| *o += x);
    }
    // Each first atom's rows are one task's: it takes, from every triple
    // of atoms that holds it, the entries whose first coordinate is its.
    let mut g = vec![0.0; n3 * n3 * n3 * n3];
    g.par_chunks_mut(3 * n3 * n3 * n3)
        .enumerate()
        .for_each(|(first, rows)| {
            let mut wide = Box::new([0.0; NINE]);
            let mut scratch = Box::new([0.0; NINE]);
            for (triple, mine) in kept.as_chunks::<TERMS>().0.iter().enumerate() {
                let atoms = [
                    triple / (natoms * natoms),
                    triple / natoms % natoms,
                    triple % natoms,
                ];
                if !atoms.contains(&first) || mine.iter().all(|&v| v == 0.0) {
                    continue;
                }
                all_nine(mine, &all, &mut wide, &mut scratch);
                let row = |x: usize| 3 * atoms[x / 3] + x % 3;
                for x1 in (0..9).filter(|x1| atoms[x1 / 3] == first) {
                    for x2 in 0..9 {
                        for x3 in 0..9 {
                            let at = (((x1 % 3) * n3 + row(x2)) * n3 + row(x3)) * n3;
                            let from = ((x1 * 9 + x2) * 9 + x3) * 9;
                            for x4 in 0..9 {
                                rows[at + row(x4)] += wide[from + x4];
                            }
                        }
                    }
                }
            }
        });
    g
}
