//! The nuclear attraction's derivative, `Σ M dV/dR`, with
//! `V_mn = -Σ_C Z_C <m|1/|r - R_C||n>`.
//!
//! McMurchie-Davidson: the bra's and the ket's derivatives come from the
//! Hermite expansion `E^(ij)_t` one order up on each side, against the
//! Hermite Coulomb integrals `R_tuv` to `la + lb + 1`. The operator moves
//! with its nucleus, and V is translationally invariant, so nucleus C's
//! derivative is minus the bra's and the ket's together. Every pair counts,
//! one-atom pairs included (their nucleus terms are not zero).

use std::f64::consts::PI;

use fb_basis::BasisSet;
use fb_integrals_host::v_potential_en::PointCharge;

use crate::boys::{MAX_ORDER, boys};
use crate::shell::{by_centre, cartesian_block, fold_pairs, pairs, shells, symmetrized};

/// One past the largest Hermite index a derivative reads, `la + lb + 2`:
/// two shells of `l = 6`.
const MAX_T: usize = 15;

/// The two-centre Hermite expansion of one axis, `E^(ij)_t`, `i <= la`,
/// `j <= lb`, at `(i * (lb + 1) + j) * d + t`, `d = la + lb + 1`, of
/// `x_A^i x_B^j exp(-a x_A² - b x_B²) = exp(-mu X²) Σ_t E^(ij)_t Λ_t`.
fn hermite_expansion(la: usize, lb: usize, p: f64, pa: f64, pb: f64, e: &mut [f64]) {
    let d = la + lb + 1;
    let db = lb + 1;
    let half = 0.5 / p;
    let e = &mut e[..(la + 1) * db * d];
    e.fill(0.0);
    e[0] = 1.0;
    let step = |e: &mut [f64], from: usize, to: usize, top: usize, x: f64| {
        for t in 0..=top + 1 {
            let below = if t > 0 { e[from + t - 1] } else { 0.0 };
            let above = if t < top { e[from + t + 1] } else { 0.0 };
            e[to + t] = half.mul_add(below, x.mul_add(e[from + t], (t + 1) as f64 * above));
        }
    };
    for i in 0..la {
        step(e, i * db * d, (i + 1) * db * d, i, pa);
    }
    for i in 0..=la {
        for j in 0..lb {
            step(e, (i * db + j) * d, (i * db + j + 1) * d, i + j, pb);
        }
    }
}

/// The Hermite Coulomb integrals `R^0_tuv`, `t + u + v <= l`, at exponent
/// `p` over `r`, at `(t * d + u) * d + v`, `d = l + 1`; `work` is scratch of
/// `(l + 1)⁴`.
fn hermite_coulomb(l: usize, p: f64, r: [f64; 3], out: &mut [f64], work: &mut [f64]) {
    let d = l + 1;
    let at = |n: usize, t: usize, u: usize, v: usize| ((n * d + t) * d + u) * d + v;
    let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    let mut f = [0.0; MAX_ORDER + 1];
    boys(p * r2, &mut f[..=l]);
    let mut power = 1.0;
    for n in 0..=l {
        work[at(n, 0, 0, 0)] = power * f[n];
        power *= -2.0 * p;
    }
    for order in 1..=l {
        for t in 0..=order {
            for u in 0..=order - t {
                let v = order - t - u;
                let (x, count, one, two) = if t > 0 {
                    (r[0], t - 1, at(1, t - 1, u, v), at(1, t.max(2) - 2, u, v))
                } else if u > 0 {
                    (r[1], u - 1, at(1, t, u - 1, v), at(1, t, u.max(2) - 2, v))
                } else {
                    (r[2], v - 1, at(1, t, u, v - 1), at(1, t, u, v.max(2) - 2))
                };
                let here = at(0, t, u, v);
                for n in 0..=l - order {
                    let o = n * d * d * d;
                    work[here + o] = (count as f64).mul_add(work[two + o], x * work[one + o]);
                }
            }
        }
    }
    out[..d * d * d].copy_from_slice(&work[..d * d * d]);
}

/// `Σ_mn M_mn dV_mn/dR` over `basis` and the nuclei `charges` (molecule
/// order, one per atom of `basis`), `n_atom × 3` at `[3 A + k]`, for the
/// spherical `m`, `nao_sphe²` column-major (symmetrized first): the
/// bra's, the ket's and the nucleus's derivatives together.
#[must_use]
pub fn potential_gradient(basis: &BasisSet, charges: &[PointCharge], m: &[f64]) -> Vec<f64> {
    let sh = shells(basis);
    let ns = basis.nao_sphe() as usize;
    let m = symmetrized(m, ns, "m");
    assert_eq!(
        charges.len(),
        basis.natoms() as usize,
        "one charge per atom"
    );
    let work = pairs(sh.len(), |_, _| true);
    fold_pairs(&work, 3 * basis.natoms() as usize, |g, a, b| {
        let (sa, sb) = (&sh[a], &sh[b]);
        let (la, lb) = (sa.l, sb.l);
        let ncb = sb.ncart();
        let block = cartesian_block(&m, ns, sa, sb);
        // E one order up on each side; R to la + lb + 1.
        let (ea_l, eb_l) = (la + 1, lb + 1);
        let d = ea_l + eb_l + 1;
        let db = eb_l + 1;
        let lr = la + lb + 1;
        let dr = lr + 1;
        let stride = (ea_l + 1) * db * d;
        let mut e = vec![0.0; 3 * stride];
        let mut r = vec![0.0; dr * dr * dr];
        let mut rw = vec![0.0; dr * dr * dr * dr];
        assert!(dr < MAX_T, "la + lb + 1 is below MAX_T");
        let cube = dr * dr * dr;
        let mut x = vec![0.0; 6 * cube];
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
                let ex =
                    |k: usize, i: usize, j: usize, t: usize| e[k * stride + (i * db + j) * d + t];
                // The matrix in Hermite space, the bra's and the ket's
                // derivative along each axis: what every nucleus's R meets.
                x.fill(0.0);
                for (ma, pa) in sa.powers.iter().enumerate() {
                    for (mb, pb) in sb.powers.iter().enumerate() {
                        let mv = block[ma * ncb + mb];
                        if mv == 0.0 {
                            continue;
                        }
                        let n = [0, 1, 2].map(|q| pa[q] + pb[q]);
                        // f[kind][q][t]: E plain, by the bra's centre, by the ket's.
                        let f: [[[f64; MAX_T]; 3]; 3] = std::array::from_fn(|kind| {
                            std::array::from_fn(|q| {
                                std::array::from_fn(|t| match kind {
                                    _ if t > n[q] + 1 => 0.0,
                                    0 => ex(q, pa[q], pb[q], t),
                                    1 => by_centre(xa, pa[q], |i| ex(q, i, pb[q], t)),
                                    _ => by_centre(xb, pb[q], |j| ex(q, pa[q], j, t)),
                                })
                            })
                        });
                        for side in 0..2 {
                            for k in 0..3 {
                                let pick =
                                    |q: usize| if q == k { &f[side + 1][q] } else { &f[0][q] };
                                let top = |q: usize| if q == k { n[q] + 1 } else { n[q] };
                                let (fx, fy, fz) = (pick(0), pick(1), pick(2));
                                let out = &mut x[(3 * side + k) * cube..][..cube];
                                for (tt, &ft) in fx.iter().enumerate().take(top(0) + 1) {
                                    if ft == 0.0 {
                                        continue;
                                    }
                                    for (u, &fu) in fy.iter().enumerate().take(top(1) + 1) {
                                        let w = mv * ft * fu;
                                        if w == 0.0 {
                                            continue;
                                        }
                                        let row = &mut out[(tt * dr + u) * dr..][..=top(2)];
                                        for (o, &fv) in row.iter_mut().zip(fz) {
                                            *o += w * fv;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for (c_atom, charge) in charges.iter().enumerate() {
                    let rpc = [0, 1, 2].map(|k| pc[k] - charge.position[k]);
                    hermite_coulomb(lr, p, rpc, &mut r, &mut rw);
                    let pref = -charge.charge * 2.0 * PI / p * kab * ca * cb * weight;
                    let dot = |i: usize| -> f64 {
                        x[i * cube..(i + 1) * cube]
                            .iter()
                            .zip(&r)
                            .map(|(a, b)| a * b)
                            .sum()
                    };
                    for k in 0..3 {
                        let (fa, fb) = (pref * dot(k), pref * dot(3 + k));
                        g[3 * sa.atom + k] += fa;
                        g[3 * sb.atom + k] += fb;
                        g[3 * c_atom + k] -= fa + fb;
                    }
                }
            }
        }
    })
}
