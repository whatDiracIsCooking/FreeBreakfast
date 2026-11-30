//! The nuclear attraction's second derivative, `Σ M d²V/dR dR'`, with
//! `V_mn = -Σ_C Z_C <m|1/|r - R_C||n>`.
//!
//! McMurchie-Davidson, as `one_electron_gradients`'s: the Hermite
//! expansion `E^(ij)_t` two orders up on each side, each axis's under all
//! six of `second`'s kinds, against the Hermite Coulomb integrals `R_tuv`
//! to `la + lb + 2`.
//!
//! **Once per primitive pair.** The matrix is contracted into Hermite
//! space for each of the 21 second derivatives by the bra's and the ket's
//! centres, so a nucleus costs its `R_tuv` and 21 dot products over
//! `t + u + v <= la + lb + 2`.
//!
//! **The nucleus's blocks by translation.** The operator moves with its
//! nucleus and V is translationally invariant, so `d/dC` is minus the
//! bra's and the ket's derivatives together: the bra-nucleus block is
//! minus (bra-bra + bra-ket), the ket-nucleus one minus (ket-bra +
//! ket-ket), and the nucleus-nucleus one all four together. Every pair
//! counts, one-atom pairs included.

use std::f64::consts::PI;

use fb_basis::BasisSet;
use fb_integrals_host::v_potential_en::PointCharge;

use crate::hermite::{hermite_coulomb, hermite_expansion};
use crate::second::{KINDS, ORDER, TERMS, scatter, six, slot, terms};
use crate::shell::{cartesian_block, fold_pairs, pairs, shells, symmetrized};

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

/// `Σ_mn M_mn d²V_mn/dR_Ak dR_Bl` over `basis` and the nuclei `charges`
/// (molecule order, one per atom of `basis`), `3 n_atom × 3 n_atom` at
/// `[(3 A + k) 3 n_atom + (3 B + l)]`, for the spherical `m`, `nao_sphe²`
/// column-major (symmetrized first): the bra's, the ket's and the
/// nucleus's derivatives together.
#[must_use]
pub fn potential_hessian(basis: &BasisSet, charges: &[PointCharge], m: &[f64]) -> Vec<f64> {
    let sh = shells(basis);
    let ns = basis.nao_sphe() as usize;
    let m = symmetrized(m, ns, "m");
    let natoms = basis.natoms() as usize;
    assert_eq!(charges.len(), natoms, "one charge per atom");
    let n3 = 3 * natoms;
    let all = terms();
    let work = pairs(sh.len(), |_, _| true);
    fold_pairs(&work, n3 * n3, |g, a, b| {
        let (sa, sb) = (&sh[a], &sh[b]);
        let (la, lb) = (sa.l, sb.l);
        let ncb = sb.ncart();
        let block = cartesian_block(&m, ns, sa, sb);
        // E two orders up on each side; R to la + lb + 2.
        let (ea_l, eb_l) = (la + 2, lb + 2);
        let d = ea_l + eb_l + 1;
        let db = eb_l + 1;
        let stride = (ea_l + 1) * db * d;
        let mut e = vec![0.0; 3 * stride];
        let lr = la + lb + 2;
        let dr = lr + 1;
        let cube = dr * dr * dr;
        let mut r = vec![0.0; cube];
        let mut rw = vec![0.0; cube * dr];
        // Each axis's expansion under each kind, to t = i + j + 2:
        // der[((q plane + i w + j) KINDS + kind) dr + t].
        let w = lb + 1;
        let plane = (la + 1) * w;
        let mut der = vec![0.0; 3 * plane * KINDS * dr];
        let mut x = vec![0.0; TERMS * cube];
        // The bra's and the ket's blocks, and each nucleus's: its six
        // rows against the bra's and the ket's axes, then its own nine.
        let mut ab = [0.0; TERMS];
        let mut nucleus = vec![0.0; 27 * natoms];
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
                            for t in 0..=i + j + 2 {
                                let ex = |i: usize, j: usize| e[q * stride + (i * db + j) * d + t];
                                let at = (q * plane + i * w + j) * KINDS;
                                for (kind, v) in six(xa, xb, i, j, &ex).into_iter().enumerate() {
                                    der[(at + kind) * dr + t] = v;
                                }
                            }
                        }
                    }
                }
                // The matrix in Hermite space, once per second derivative:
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
                                let at = ((q * plane + pa[q] * w + pb[q]) * KINDS + kind) * dr;
                                &der[at..=at + pa[q] + pb[q] + ORDER[kind]]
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
                for (charge, mine) in charges.iter().zip(nucleus.as_chunks_mut::<27>().0) {
                    let rpc = [0, 1, 2].map(|k| pc[k] - charge.position[k]);
                    hermite_coulomb(lr, p, rpc, &mut r, &mut rw);
                    let pref = -charge.charge * 2.0 * PI / p * kab * ca * cb * weight;
                    // f[(side, k)][(side, l)]: the bra's and the ket's
                    // second derivatives at this nucleus.
                    let mut f = [[0.0; 6]; 6];
                    for (it, term) in all.iter().enumerate() {
                        let v = pref * dot_below(&x[it * cube..(it + 1) * cube], &r, dr);
                        ab[it] += v;
                        let row = 3 * term.sides[0] + term.axes[0];
                        let col = 3 * term.sides[1] + term.axes[1];
                        f[row][col] = v;
                        f[col][row] = v;
                    }
                    for (row, fr) in f.iter().enumerate() {
                        for l in 0..3 {
                            let both = fr[l] + fr[3 + l];
                            mine[3 * row + l] -= both;
                            mine[18 + 3 * (row % 3) + l] += both;
                        }
                    }
                }
            }
        }
        let atoms = [sa.atom, sb.atom];
        scatter(g, n3, 1, &all, atoms, &ab);
        for (c_atom, mine) in nucleus.as_chunks::<27>().0.iter().enumerate() {
            for row in 0..6 {
                let centre = [atoms[row / 3], row % 3];
                for l in 0..3 {
                    let v = mine[3 * row + l];
                    g[slot(n3, 1, centre, [c_atom, l])] += v;
                    g[slot(n3, 1, [c_atom, l], centre)] += v;
                }
            }
            for k in 0..3 {
                for l in 0..3 {
                    g[slot(n3, 1, [c_atom, k], [c_atom, l])] += mine[18 + 3 * k + l];
                }
            }
        }
    })
}
