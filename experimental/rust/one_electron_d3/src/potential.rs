//! The nuclear attraction's third derivative, `Σ M d³V/dR dR' dR''`, with
//! `V_mn = -Σ_C Z_C <m|1/|r - R_C||n>`.
//!
//! McMurchie-Davidson, as `one_electron_hessians`'s: the Hermite
//! expansion `E^(ij)_t` three orders up on each side, each axis's under
//! all ten of `third`'s kinds, against the Hermite Coulomb integrals
//! `R_tuv` to `la + lb + 3`.
//!
//! **Once per primitive pair.** The matrix is contracted into Hermite
//! space for each of the 56 third derivatives by the bra's and the ket's
//! centres, so a nucleus costs its `R_tuv` and 56 dot products over
//! `t + u + v <= la + lb + 3`.
//!
//! **The nucleus's blocks by translation.** The operator moves with its
//! nucleus and V is translationally invariant, so `d/dC` is minus the
//! bra's and the ket's derivatives together. A shell pair keeps each
//! nucleus's 56 numbers and, once its primitives are done, carries them
//! to all nine coordinates of the bra, the ket and that nucleus: 729
//! entries, each a signed sum of up to eight of the 56. Every pair
//! counts, one-atom pairs included.
//!
//! **One tensor per thread.** Every shell pair writes to every atom, so
//! each rayon thread adds into a tensor of its own and they are summed at
//! the end.

use std::f64::consts::PI;
use std::sync::Mutex;

use fb_basis::BasisSet;
use fb_integrals_host::v_potential_en::PointCharge;
use rayon::prelude::*;

use crate::hermite::{hermite_coulomb, hermite_expansion};
use crate::shell::{cartesian_block, pairs, shells, symmetrized};
use crate::third::{HITS, KINDS, TERMS, slot, ten, terms};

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

/// The bra's and the ket's coordinates (`3 side + axis`) that coordinate
/// `x` of nine stands for, and their sign: itself, or for the nucleus's
/// axis (`x >= 6`) minus the bra's and the ket's along it.
fn sources(x: usize) -> (f64, [usize; 2], usize) {
    if x < 6 {
        (1.0, [x, x], 1)
    } else {
        (-1.0, [x - 6, x - 3], 2)
    }
}

/// `Σ_mn M_mn d³V_mn/dR_Ak dR_Bl dR_Cm` over `basis` and the nuclei
/// `charges` (molecule order, one per atom of `basis`), `(3 n_atom)³` at
/// `[((3 A + k) 3 n_atom + (3 B + l)) 3 n_atom + (3 C + m)]`, for the
/// spherical `m`, `nao_sphe²` column-major (symmetrized first): the
/// bra's, the ket's and the nucleus's derivatives together.
#[must_use]
pub fn potential_third(basis: &BasisSet, charges: &[PointCharge], m: &[f64]) -> Vec<f64> {
    let sh = shells(basis);
    let ns = basis.nao_sphe() as usize;
    let m = symmetrized(m, ns, "m");
    let natoms = basis.natoms() as usize;
    assert_eq!(charges.len(), natoms, "one charge per atom");
    let n3 = 3 * natoms;
    let all = terms();
    // The term of each triple of the six coordinates, in any order.
    let mut term_of = [[[0usize; 6]; 6]; 6];
    for (it, term) in all.iter().enumerate() {
        let [x, y, z] = term.coords;
        for [p, q, r] in [
            [x, y, z],
            [x, z, y],
            [y, x, z],
            [y, z, x],
            [z, x, y],
            [z, y, x],
        ] {
            term_of[p][q][r] = it;
        }
    }
    let work = pairs(sh.len(), |_, _| true);
    let tensors: Vec<Mutex<Vec<f64>>> = (0..rayon::current_num_threads().max(1))
        .map(|_| Mutex::new(Vec::new()))
        .collect();
    work.par_iter().for_each(|&(a, b)| {
        let (sa, sb) = (&sh[a], &sh[b]);
        let (la, lb) = (sa.l, sb.l);
        let ncb = sb.ncart();
        let block = cartesian_block(&m, ns, sa, sb);
        // E three orders up on each side; R to la + lb + 3.
        let (ea_l, eb_l) = (la + 3, lb + 3);
        let d = ea_l + eb_l + 1;
        let db = eb_l + 1;
        let stride = (ea_l + 1) * db * d;
        let mut e = vec![0.0; 3 * stride];
        let lr = la + lb + 3;
        let dr = lr + 1;
        let cube = dr * dr * dr;
        let mut r = vec![0.0; cube];
        let mut rw = vec![0.0; cube * dr];
        // Each axis's expansion under each kind, to t = i + j + 3:
        // der[((q plane + i w + j) KINDS + kind) dr + t].
        let w = lb + 1;
        let plane = (la + 1) * w;
        let mut der = vec![0.0; 3 * plane * KINDS * dr];
        let mut x = vec![0.0; TERMS * cube];
        // Each nucleus's 56 third derivatives by the bra's and the ket's
        // centres.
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
                            for t in 0..=i + j + 3 {
                                let ex = |i: usize, j: usize| e[q * stride + (i * db + j) * d + t];
                                let at = (q * plane + i * w + j) * KINDS;
                                for (kind, v) in ten(xa, xb, i, j, &ex).into_iter().enumerate() {
                                    der[(at + kind) * dr + t] = v;
                                }
                            }
                        }
                    }
                }
                // The matrix in Hermite space, once per third derivative:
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
        let at = rayon::current_thread_index().unwrap_or(0) % tensors.len();
        let mut g = tensors[at]
            .lock()
            .expect("no thread panicked with its tensor");
        if g.is_empty() {
            g.resize(n3 * n3 * n3, 0.0);
        }
        for (c_atom, mine) in nucleus.as_chunks::<TERMS>().0.iter().enumerate() {
            let atoms = [sa.atom, sb.atom, c_atom];
            let row = |x: usize| 3 * atoms[x / 3] + x % 3;
            for x1 in 0..9 {
                let (s1, c1, n1) = sources(x1);
                for x2 in 0..9 {
                    let (s2, c2, n2) = sources(x2);
                    for x3 in 0..9 {
                        let (s3, c3, n3s) = sources(x3);
                        let mut v = 0.0;
                        for &p in &c1[..n1] {
                            for &q in &c2[..n2] {
                                for &t in &c3[..n3s] {
                                    v += mine[term_of[p][q][t]];
                                }
                            }
                        }
                        g[slot(n3, 1, [row(x1), row(x2), row(x3)])] += s1 * s2 * s3 * v;
                    }
                }
            }
        }
    });
    let mut total = vec![0.0; n3 * n3 * n3];
    for g in tensors {
        let g = g.into_inner().expect("no thread panicked with its tensor");
        total.iter_mut().zip(&g).for_each(|(o, x)| *o += x);
    }
    total
}
