//! The host half of the gradient: the nuclear derivatives of S, T, V and
//! the metric (P|Q), each contracted with a caller's matrix, on rayon's
//! threads. Plain Rust, no device.
//!
//! **Spherical matrices, Cartesian primitives, one shell pair at a time.**
//! Every integral here is formed over raw Cartesian primitives
//! `x^i y^j z^k exp(-a r²)` with the coefficients as the basis holds them
//! (place it `primitive_normalized()`), and every matrix the caller passes
//! is spherical (`nao_sphe²`). Each shell pair carries its own block of the
//! matrix to its Cartesian functions, `M_ab,cart = U_a M_ab U_bᵀ` with each
//! shell's solid-harmonic block (`fb_basis::SolidHarmonics`), before its
//! primitives: `Σ M_sph X_sph = Σ M_cart X_cart` for `X_sph = Uᵀ X_cart U`,
//! pair by pair. No basis-wide transform is formed, and no Cartesian
//! matrix: the route `ssgeri3` takes on the device, cell by cell.
//!
//! **The derivatives.** A primitive's derivative by its own centre is
//! `∂/∂A_x [x_A^i e^(-a x_A²)] = 2a x_A^(i+1) e^(..) - i x_A^(i-1) e^(..)`.
//!
//! - S and T (Obara-Saika per axis): the derivative on the bra's centre;
//!   the ket's is its negative (translational invariance), so a shell pair
//!   on one atom adds nothing and is skipped.
//! - V (McMurchie-Davidson): the bra's and the ket's derivatives from the
//!   Hermite expansion `E^(ij)_t` one order up on each side, and the
//!   nucleus's as minus their sum.
//! - (P|Q) (McMurchie-Davidson, one Hermite Gaussian per electron): `E`
//!   does not move with the centre, so `∂(P|Q)/∂A_x` is the same sum with
//!   `R_(t+1)uv`, and `∂/∂B = -∂/∂A`.
//!
//! Each derivative is summed over the ordered pairs a symmetric matrix
//! contracts with: an unordered shell pair `{a, b}`, `a != b`, counts
//! twice.

use std::f64::consts::PI;

use fb_basis::{BasisSet, SolidHarmonics};
use fb_integrals_host::v_potential_en::PointCharge;
use rayon::prelude::*;

use crate::boys::boys;

/// One shell as the host loops read it.
struct CShell {
    l: usize,
    center: [f64; 3],
    atom: usize,
    /// The shell's first spherical AO.
    off_sph: usize,
    prims: Vec<(f64, f64)>,
    powers: Vec<[usize; 3]>,
    /// Its solid harmonics' scaled block, `ncart × nsph` column-major:
    /// `u[i + ncart m]`, the coefficient of Cartesian `i` in harmonic `m`.
    u: Vec<f64>,
}

impl CShell {
    fn nsph(&self) -> usize {
        2 * self.l + 1
    }
}

/// The shells of `basis`, each with its atom (from the basis's atom
/// ranges), its first spherical AO and its harmonics' block.
fn shells(basis: &BasisSet) -> Vec<CShell> {
    let mut atom_of = vec![0usize; basis.nshells() as usize];
    for a in 0..basis.natoms() {
        let first = basis.atom_shell_offset(a) as usize;
        let count = basis.atom_shell_count(a) as usize;
        atom_of[first..first + count].fill(a as usize);
    }
    basis
        .shells()
        .iter()
        .enumerate()
        .map(|(s, sh)| {
            let c = sh.center();
            let l = sh.angular_momentum();
            let harmonics = SolidHarmonics::new(l);
            let nc = harmonics.ncart();
            let mut u = vec![0.0; nc * harmonics.nsph()];
            for m in 0..harmonics.nsph() {
                for term in harmonics.column(m) {
                    u[term.index + nc * m] = term.c;
                }
            }
            CShell {
                l: l as usize,
                center: [c.x, c.y, c.z],
                atom: atom_of[s],
                off_sph: basis.ao_offset_sphe(s as u32) as usize,
                prims: sh
                    .primitives()
                    .iter()
                    .map(|p| (p.exponent, p.coefficient))
                    .collect(),
                powers: harmonics.powers().to_vec(),
                u,
            }
        })
        .collect()
}

/// Shell pair `(sa, sb)`'s block of the spherical `ns²` matrix `m`
/// (column-major), carried to the pair's Cartesian functions,
/// `U_a m_ab U_bᵀ`: `ncart_a × ncart_b` at `ia * ncart_b + ib`.
fn cartesian_block(m: &[f64], ns: usize, sa: &CShell, sb: &CShell) -> Vec<f64> {
    let (nca, ncb) = (sa.powers.len(), sb.powers.len());
    let (nsa, nsb) = (sa.nsph(), sb.nsph());
    // half[mu][jb] = Σ_nu m[a + mu, b + nu] U_b[jb, nu]
    let mut half = vec![0.0; nsa * ncb];
    for mu in 0..nsa {
        for jb in 0..ncb {
            half[mu * ncb + jb] = (0..nsb)
                .map(|nu| m[(sa.off_sph + mu) + ns * (sb.off_sph + nu)] * sb.u[jb + ncb * nu])
                .sum();
        }
    }
    let mut out = vec![0.0; nca * ncb];
    for ia in 0..nca {
        for jb in 0..ncb {
            out[ia * ncb + jb] = (0..nsa)
                .map(|mu| sa.u[ia + nca * mu] * half[mu * ncb + jb])
                .sum();
        }
    }
    out
}

/// The one-dimensional overlaps `s[i][j]` of `x_A^i x_B^j exp(-a x_A² - b
/// x_B²)` over the line, `i <= imax`, `j <= jmax`, at `i * (jmax + 1) + j`
/// (Obara-Saika).
fn overlap_1d(imax: usize, jmax: usize, a: f64, b: f64, xa: f64, xb: f64, s: &mut [f64]) {
    let p = a + b;
    let xp = (a * xa + b * xb) / p;
    let (pa, pb) = (xp - xa, xp - xb);
    let half = 0.5 / p;
    let w = jmax + 1;
    s[0] = (PI / p).sqrt() * (-a * b / p * (xa - xb) * (xa - xb)).exp();
    for i in 0..imax {
        let lower = if i > 0 { s[(i - 1) * w] } else { 0.0 };
        s[(i + 1) * w] = pa * s[i * w] + half * i as f64 * lower;
    }
    for j in 0..jmax {
        for i in 0..=imax {
            let li = if i > 0 { s[(i - 1) * w + j] } else { 0.0 };
            let lj = if j > 0 { s[i * w + j - 1] } else { 0.0 };
            s[i * w + j + 1] = pb * s[i * w + j] + half * (i as f64 * li + j as f64 * lj);
        }
    }
}

/// The unordered shell pairs `(a, b)`, `a <= b`, with `keep`.
fn pairs(n: usize, keep: impl Fn(usize, usize) -> bool) -> Vec<(usize, usize)> {
    (0..n)
        .flat_map(|a| (a..n).map(move |b| (a, b)))
        .filter(|&(a, b)| keep(a, b))
        .collect()
}

/// `Σ_mn W_mn dS_mn/dR` and `Σ_mn D_mn dT_mn/dR` over `basis`, `n_atom × 3`
/// each, `[3 A + k]`, for the symmetric spherical `w` and `d`, `nao_sphe²`.
#[must_use]
pub fn overlap_kinetic_gradient(basis: &BasisSet, w: &[f64], d: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let sh = shells(basis);
    let ns = basis.nao_sphe() as usize;
    assert_eq!(w.len(), ns * ns, "w is nao_sphe²");
    assert_eq!(d.len(), ns * ns, "d is nao_sphe²");
    let n_g = 3 * basis.natoms() as usize;
    let work = pairs(sh.len(), |a, b| sh[a].atom != sh[b].atom);
    let zero = || (vec![0.0; n_g], vec![0.0; n_g]);
    work.par_iter()
        .fold(zero, |(mut gs, mut gt), &(a, b)| {
            let (sa, sb) = (&sh[a], &sh[b]);
            let (la, lb) = (sa.l, sb.l);
            let ncb = sb.powers.len();
            let (wb, db) = (
                cartesian_block(w, ns, sa, sb),
                cartesian_block(d, ns, sa, sb),
            );
            // s to (la + 1, lb + 2): T reads j + 2, the derivative i + 1.
            let (im, jm) = (la + 2, lb + 2);
            let w = jm + 1;
            let mut s = vec![0.0; 3 * (im + 1) * w];
            let (mut ds, mut dt) = ([0.0; 3], [0.0; 3]);
            for &(ea, ca) in &sa.prims {
                for &(eb, cb) in &sb.prims {
                    for k in 0..3 {
                        let block = &mut s[k * (im + 1) * w..(k + 1) * (im + 1) * w];
                        overlap_1d(im, jm, ea, eb, sa.center[k], sb.center[k], block);
                    }
                    let at = |k: usize, i: usize, j: usize| s[k * (im + 1) * w + i * w + j];
                    // The one-dimensional kinetic integral, from the overlaps.
                    let t1 = |k: usize, i: usize, j: usize| {
                        let mut v =
                            eb * (2 * j + 1) as f64 * at(k, i, j) - 2.0 * eb * eb * at(k, i, j + 2);
                        if j >= 2 {
                            v -= 0.5 * (j * (j - 1)) as f64 * at(k, i, j - 2);
                        }
                        v
                    };
                    let d1 = |k: usize, i: usize, j: usize| {
                        let mut v = 2.0 * ea * at(k, i + 1, j);
                        if i >= 1 {
                            v -= i as f64 * at(k, i - 1, j);
                        }
                        v
                    };
                    let dt1 = |k: usize, i: usize, j: usize| {
                        let mut v = 2.0 * ea * t1(k, i + 1, j);
                        if i >= 1 {
                            v -= i as f64 * t1(k, i - 1, j);
                        }
                        v
                    };
                    let c = 2.0 * ca * cb;
                    for (ma, pa) in sa.powers.iter().enumerate() {
                        for (mb, pb) in sb.powers.iter().enumerate() {
                            let (wv, dv) = (wb[ma * ncb + mb], db[ma * ncb + mb]);
                            let sv = [0, 1, 2].map(|k| at(k, pa[k], pb[k]));
                            let tv = [0, 1, 2].map(|k| t1(k, pa[k], pb[k]));
                            for k in 0..3 {
                                let (k1, k2) = ((k + 1) % 3, (k + 2) % 3);
                                let dsk = d1(k, pa[k], pb[k]);
                                let dtk = dt1(k, pa[k], pb[k]);
                                ds[k] += c * wv * dsk * sv[k1] * sv[k2];
                                dt[k] += c
                                    * dv
                                    * (dtk * sv[k1] * sv[k2]
                                        + dsk * (tv[k1] * sv[k2] + sv[k1] * tv[k2]));
                            }
                        }
                    }
                }
            }
            for k in 0..3 {
                gs[3 * sa.atom + k] += ds[k];
                gs[3 * sb.atom + k] -= ds[k];
                gt[3 * sa.atom + k] += dt[k];
                gt[3 * sb.atom + k] -= dt[k];
            }
            (gs, gt)
        })
        .reduce(zero, |(mut a, mut b), (c, d)| {
            add(&mut a, &c);
            add(&mut b, &d);
            (a, b)
        })
}

/// `a += b`.
fn add(a: &mut [f64], b: &[f64]) {
    a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
}

/// The two-centre Hermite expansion of one axis, `E^(ij)_t`, `i <= la`,
/// `j <= lb`, at `(i * (lb + 1) + j) * d + t`, `d = la + lb + 1`, of
/// `x_A^i x_B^j exp(-a x_A² - b x_B²) = exp(-mu X²) Σ_t E^(ij)_t Λ_t`
/// (`one_electron_combined`'s, from `fb-integrals-host`'s V).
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
    let mut f = [0.0; crate::boys::MAX_ORDER + 1];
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

/// `Σ_mn D_mn dV_mn/dR` over `basis` and the nuclei `charges` (molecule
/// order, one per atom of `basis`), `n_atom × 3`, for the symmetric
/// spherical `d`, `nao_sphe²`: the bra's, the ket's and the nucleus's
/// derivative together, `V = -Σ_C Z_C <m|1/r_C|n>`.
#[must_use]
pub fn potential_gradient(basis: &BasisSet, charges: &[PointCharge], d: &[f64]) -> Vec<f64> {
    let sh = shells(basis);
    let ns = basis.nao_sphe() as usize;
    assert_eq!(d.len(), ns * ns, "d is nao_sphe²");
    let n_g = 3 * basis.natoms() as usize;
    assert_eq!(
        charges.len(),
        basis.natoms() as usize,
        "one charge per atom"
    );
    let work = pairs(sh.len(), |_, _| true);
    work.par_iter()
        .fold(
            || vec![0.0; n_g],
            |mut g, &(a, b)| {
                let (sa, sb) = (&sh[a], &sh[b]);
                let (la, lb) = (sa.l, sb.l);
                let ncb = sb.powers.len();
                let d_block = cartesian_block(d, ns, sa, sb);
                // E one order up on each side; R to la + lb + 1.
                let (ea_l, eb_l) = (la + 1, lb + 1);
                let d = ea_l + eb_l + 1;
                let db = eb_l + 1;
                let lr = la + lb + 1;
                let dr = lr + 1;
                let mut e = vec![0.0; 3 * (ea_l + 1) * db * d];
                let mut r = vec![0.0; dr * dr * dr];
                let mut rw = vec![0.0; dr * dr * dr * dr];
                let weight = if a == b { 1.0 } else { 2.0 };
                let ab2: f64 = (0..3).map(|k| (sa.center[k] - sb.center[k]).powi(2)).sum();
                for &(xa, ca) in &sa.prims {
                    for &(xb, cb) in &sb.prims {
                        let p = xa + xb;
                        let pc = [0, 1, 2].map(|k| (xa * sa.center[k] + xb * sb.center[k]) / p);
                        let kab = (-xa * xb / p * ab2).exp();
                        for k in 0..3 {
                            let block =
                                &mut e[k * (ea_l + 1) * db * d..(k + 1) * (ea_l + 1) * db * d];
                            hermite_expansion(
                                ea_l,
                                eb_l,
                                p,
                                pc[k] - sa.center[k],
                                pc[k] - sb.center[k],
                                block,
                            );
                        }
                        let ex = |k: usize, i: usize, j: usize, t: usize| {
                            e[k * (ea_l + 1) * db * d + (i * db + j) * d + t]
                        };
                        // dE on the bra's centre, and on the ket's, of one axis.
                        let dea = |k: usize, i: usize, j: usize, t: usize| {
                            let mut v = 2.0 * xa * ex(k, i + 1, j, t);
                            if i >= 1 {
                                v -= i as f64 * ex(k, i - 1, j, t);
                            }
                            v
                        };
                        let deb = |k: usize, i: usize, j: usize, t: usize| {
                            let mut v = 2.0 * xb * ex(k, i, j + 1, t);
                            if j >= 1 {
                                v -= j as f64 * ex(k, i, j - 1, t);
                            }
                            v
                        };
                        for (c_atom, charge) in charges.iter().enumerate() {
                            let rpc = [0, 1, 2].map(|k| pc[k] - charge.position[k]);
                            hermite_coulomb(lr, p, rpc, &mut r, &mut rw);
                            let rr = |t: usize, u: usize, v: usize| r[(t * dr + u) * dr + v];
                            let pref = -charge.charge * 2.0 * PI / p * kab * ca * cb * weight;
                            let (mut ga, mut gb) = ([0.0; 3], [0.0; 3]);
                            for (ma, pa) in sa.powers.iter().enumerate() {
                                for (mb, pb) in sb.powers.iter().enumerate() {
                                    let dv = d_block[ma * ncb + mb];
                                    if dv == 0.0 {
                                        continue;
                                    }
                                    let top = [0, 1, 2].map(|k| pa[k] + pb[k] + 1);
                                    for k in 0..3 {
                                        // Axis k differentiated, the other two plain.
                                        let (mut sa_k, mut sb_k) = (0.0, 0.0);
                                        for t in 0..=top[0] {
                                            for u in 0..=top[1] {
                                                for v in 0..=top[2] {
                                                    if t + u + v > lr {
                                                        continue;
                                                    }
                                                    let tuv = [t, u, v];
                                                    let mut plain = 1.0;
                                                    let mut fine = true;
                                                    for q in 0..3 {
                                                        if q == k {
                                                            continue;
                                                        }
                                                        if tuv[q] > pa[q] + pb[q] {
                                                            fine = false;
                                                            break;
                                                        }
                                                        plain *= ex(q, pa[q], pb[q], tuv[q]);
                                                    }
                                                    if !fine || plain == 0.0 {
                                                        continue;
                                                    }
                                                    let rv = rr(t, u, v) * plain;
                                                    sa_k += dea(k, pa[k], pb[k], tuv[k]) * rv;
                                                    sb_k += deb(k, pa[k], pb[k], tuv[k]) * rv;
                                                }
                                            }
                                        }
                                        ga[k] += dv * sa_k;
                                        gb[k] += dv * sb_k;
                                    }
                                }
                            }
                            for k in 0..3 {
                                let (fa, fb) = (pref * ga[k], pref * gb[k]);
                                g[3 * sa.atom + k] += fa;
                                g[3 * sb.atom + k] += fb;
                                g[3 * c_atom + k] -= fa + fb;
                            }
                        }
                    }
                }
                g
            },
        )
        .reduce(
            || vec![0.0; n_g],
            |mut a, b| {
                add(&mut a, &b);
                a
            },
        )
}

/// The one-centre Hermite expansion `x^i exp(-a x²) = Σ_t E^i_t Λ_t`,
/// `i <= l`, each `i`'s nonzero `(t, E)`.
fn one_centre(l: usize, a: f64) -> Vec<Vec<(usize, f64)>> {
    let d = l + 1;
    let mut e = vec![0.0; d * d];
    e[0] = 1.0;
    let half = 0.5 / a;
    for i in 0..l {
        for t in 0..=i + 1 {
            let below = if t > 0 { e[i * d + t - 1] } else { 0.0 };
            let above = if t < i { e[i * d + t + 1] } else { 0.0 };
            e[(i + 1) * d + t] = half * below + (t + 1) as f64 * above;
        }
    }
    (0..=l)
        .map(|i| {
            (0..=i)
                .filter(|&t| e[i * d + t] != 0.0)
                .map(|t| (t, e[i * d + t]))
                .collect()
        })
        .collect()
}

/// A shell's Cartesian functions' Hermite terms, each `(t, u, v, coef)`,
/// one list per function, for one primitive of exponent `a`.
fn hermite_terms(sh: &CShell, a: f64) -> Vec<Vec<([usize; 3], f64)>> {
    let e = one_centre(sh.l, a);
    sh.powers
        .iter()
        .map(|p| {
            let mut out = Vec::new();
            for &(t, ex) in &e[p[0]] {
                for &(u, ey) in &e[p[1]] {
                    for &(v, ez) in &e[p[2]] {
                        out.push(([t, u, v], ex * ey * ez));
                    }
                }
            }
            out
        })
        .collect()
}

/// `Σ_PQ W_PQ d(P|Q)/dR` over `aux` for each symmetric spherical matrix of
/// `w`, `naux_sphe²`, `n_atom × 3` each, in one walk over the shell pairs.
#[must_use]
pub fn metric_gradient(aux: &BasisSet, w: &[&[f64]]) -> Vec<Vec<f64>> {
    let sh = shells(aux);
    let ns = aux.nao_sphe() as usize;
    for m in w {
        assert_eq!(m.len(), ns * ns, "each w is naux_sphe²");
    }
    let n_g = 3 * aux.natoms() as usize;
    let nw = w.len();
    let work = pairs(sh.len(), |a, b| sh[a].atom != sh[b].atom);
    let zero = || vec![vec![0.0; n_g]; nw];
    work.par_iter()
        .fold(zero, |mut g, &(a, b)| {
            let (sa, sb) = (&sh[a], &sh[b]);
            let lr = sa.l + sb.l + 1;
            let dr = lr + 1;
            let mut r = vec![0.0; dr * dr * dr];
            let mut rw = vec![0.0; dr * dr * dr * dr];
            let rab = [0, 1, 2].map(|k| sa.center[k] - sb.center[k]);
            let ncb = sb.powers.len();
            let blocks: Vec<Vec<f64>> = w.iter().map(|m| cartesian_block(m, ns, sa, sb)).collect();
            let mut dg = vec![[0.0; 3]; nw];
            for &(xa, ca) in &sa.prims {
                let ha = hermite_terms(sa, xa);
                for &(xb, cb) in &sb.prims {
                    let hb = hermite_terms(sb, xb);
                    let alpha = xa * xb / (xa + xb);
                    hermite_coulomb(lr, alpha, rab, &mut r, &mut rw);
                    let rr = |t: usize, u: usize, v: usize| r[(t * dr + u) * dr + v];
                    // Both orders of the pair: the factor 2.
                    let pref = 2.0 * 2.0 * PI.powf(2.5) / (xa * xb * (xa + xb).sqrt()) * ca * cb;
                    for (ma, ta) in ha.iter().enumerate() {
                        for (mb, tb) in hb.iter().enumerate() {
                            let mut d = [0.0; 3];
                            for &(ka, ea) in ta {
                                for &(kb, eb) in tb {
                                    let sign = if (kb[0] + kb[1] + kb[2]) % 2 == 1 {
                                        -1.0
                                    } else {
                                        1.0
                                    };
                                    let c = ea * eb * sign;
                                    let s = [ka[0] + kb[0], ka[1] + kb[1], ka[2] + kb[2]];
                                    d[0] += c * rr(s[0] + 1, s[1], s[2]);
                                    d[1] += c * rr(s[0], s[1] + 1, s[2]);
                                    d[2] += c * rr(s[0], s[1], s[2] + 1);
                                }
                            }
                            for (iw, block) in blocks.iter().enumerate() {
                                let wv = pref * block[ma * ncb + mb];
                                for k in 0..3 {
                                    dg[iw][k] += wv * d[k];
                                }
                            }
                        }
                    }
                }
            }
            for (iw, d) in dg.iter().enumerate() {
                for k in 0..3 {
                    g[iw][3 * sa.atom + k] += d[k];
                    g[iw][3 * sb.atom + k] -= d[k];
                }
            }
            g
        })
        .reduce(zero, |mut a, b| {
            for (x, y) in a.iter_mut().zip(&b) {
                add(x, y);
            }
            a
        })
}

/// The metric `(P|Q)` over `aux`, `naux_sphe²` column-major, by the same
/// expansion as [`metric_gradient`], each shell pair's Cartesian block
/// carried to the solid harmonics, `U_aᵀ M_ab U_b`: what its tests check
/// the conventions with, against `fb-integrals-host`'s.
#[must_use]
pub fn metric(aux: &BasisSet) -> Vec<f64> {
    let sh = shells(aux);
    let ns = aux.nao_sphe() as usize;
    let mut m = vec![0.0; ns * ns];
    for sa in &sh {
        for sb in &sh {
            let (nca, ncb) = (sa.powers.len(), sb.powers.len());
            let mut block = vec![0.0; nca * ncb];
            let lr = sa.l + sb.l;
            let dr = lr + 1;
            let mut r = vec![0.0; dr * dr * dr];
            let mut rw = vec![0.0; dr * dr * dr * dr];
            let rab = [0, 1, 2].map(|k| sa.center[k] - sb.center[k]);
            for &(xa, ca) in &sa.prims {
                let ha = hermite_terms(sa, xa);
                for &(xb, cb) in &sb.prims {
                    let hb = hermite_terms(sb, xb);
                    hermite_coulomb(lr, xa * xb / (xa + xb), rab, &mut r, &mut rw);
                    let pref = 2.0 * PI.powf(2.5) / (xa * xb * (xa + xb).sqrt()) * ca * cb;
                    for (ma, ta) in ha.iter().enumerate() {
                        for (mb, tb) in hb.iter().enumerate() {
                            let mut v = 0.0;
                            for &(ka, ea) in ta {
                                for &(kb, eb) in tb {
                                    let sign = if (kb[0] + kb[1] + kb[2]) % 2 == 1 {
                                        -1.0
                                    } else {
                                        1.0
                                    };
                                    let s = [ka[0] + kb[0], ka[1] + kb[1], ka[2] + kb[2]];
                                    v += ea * eb * sign * r[(s[0] * dr + s[1]) * dr + s[2]];
                                }
                            }
                            block[ma * ncb + mb] += pref * v;
                        }
                    }
                }
            }
            for mu in 0..sa.nsph() {
                for nu in 0..sb.nsph() {
                    let mut v = 0.0;
                    for ia in 0..nca {
                        for jb in 0..ncb {
                            v += sa.u[ia + nca * mu] * block[ia * ncb + jb] * sb.u[jb + ncb * nu];
                        }
                    }
                    m[(sa.off_sph + mu) + ns * (sb.off_sph + nu)] = v;
                }
            }
        }
    }
    m
}

/// The nuclear repulsion's gradient, `n_atom × 3`.
#[must_use]
pub fn nuclear_repulsion_gradient(charges: &[PointCharge]) -> Vec<f64> {
    let mut g = vec![0.0; 3 * charges.len()];
    for (a, ca) in charges.iter().enumerate() {
        for (b, cb) in charges.iter().enumerate() {
            if a == b {
                continue;
            }
            let r = [0, 1, 2].map(|k| ca.position[k] - cb.position[k]);
            let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            for k in 0..3 {
                g[3 * a + k] -= ca.charge * cb.charge * r[k] / (d * d * d);
            }
        }
    }
    g
}
