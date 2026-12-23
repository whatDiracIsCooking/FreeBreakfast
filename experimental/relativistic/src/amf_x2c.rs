//! The atomic spin-free two-electron picture-change correction,
//! amfX2C-style (#5651): one atom's block. `notes/amf_x2c.md` is the
//! account and writes every factor out.
//!
//! For one atom, in its uncontracted primitives, with the one-electron
//! `X` and `R` of [`crate::atomic::atomic_x2c`] and the atom's spin-summed
//! two-component density `D` (`P D_c Pᵀ` of the contracted functions'
//! `D_c`, `P` the contraction), `q = 1/(4c²)`:
//!
//! ```text
//! D^LL = R D Rᵀ,   D^SL = X D^LL,   D^SS = X D^LL Xᵀ
//! F^LL = J[D^LL] + q J^bra_G[D^SS] − ½ K[D^LL]
//! F^SS = q J_G[D^LL] + q² J_H[D^SS] − ½ q² K_H[D^SS]
//! F^SL = −½ q K_G[D^SL] = (F^LS)ᵀ
//! ΔG   = Pᵀ ( Rᵀ (F^LL + F^LS X + Xᵀ F^SL + Xᵀ F^SS X) R − (J[D] − ½ K[D]) ) P
//! ```
//!
//! `J`, `K` of the ordinary one-centre ERIs (here: `fb_stamps::one_center`
//! is crate-private, so the plain class is computed by the same
//! angular-times-radial route as [`crate::scalar2e`]), `G = (SS|LL)` and
//! `H = (SS|SS)` of [`crate::scalar2e::contract`]. No SCF, no Gaunt or
//! Breit term.
//!
//! **The molecule's correction** ([`correction`], #5654) is each atom's
//! `ΔG` at its SAD density on its diagonal block, zero between atoms, in
//! [`crate::amfi::operator`]'s layout: a fixed, density-independent
//! one-electron term added to a one-electron X2C or DLU `h`. One block per
//! distinct element.

use std::f64::consts::PI;

use contracts::debug_requires;
use faer::{Mat, MatRef};
use fb_basis::molecule::Molecule;
use fb_basis::{BasisSet, Primitive, Shell, ShellStamp, SolidHarmonics};
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_core::primitives::{double_factorial_odd, factorial};
use rayon::prelude::*;

use crate::atomic::{Nucleus, atomic_x2c};
use crate::scalar2e::{self, Class};

/// The atom's picture-change correction `ΔG` (`n × n`, column-major,
/// hartree, over `shells`' spherical functions) at its spin-summed
/// two-component `density` (`n × n` column-major over the same functions,
/// the SAD stamp as [`crate::amfi::block`] takes it), nuclear charge `z`,
/// speed of light `c`. `shells` are the atom's contracted shells,
/// primitive-normalized (as `fb-integrals-host` takes them); the X2C and
/// every integral are over their distinct `(l, exponent)` primitives.
///
/// # Errors
///
/// [`atomic_x2c`]'s, for any l of the uncontracted primitives.
#[debug_requires(!shells.is_empty(), "the atom has shells")]
#[debug_requires(
    shells.windows(2).all(|w| w[0].center() == w[1].center()),
    "every shell sits on one centre"
)]
#[debug_requires(eq!(density.len(), function_count(shells).pow(2)), "density is n × n over the shells")]
#[debug_requires(c > 0.0, "c is a speed")]
pub fn block(z: i32, shells: &[Shell], density: &[f64], c: f64) -> Result<Vec<f64>> {
    let unc = Uncontracted::new(shells);
    let big = function_count(&unc.shells);
    let x2c = atomic_x2c(z, &unc.stamps, c, Nucleus::Point)?;
    let x = x2c.expand(|b| &b.x);
    let r = x2c.expand(|b| &b.r);
    let m = |a: &[f64]| MatRef::from_column_major_slice(a, big, big).to_owned();
    let (x, r) = (m(&x), m(&r));
    let p = MatRef::from_column_major_slice(&unc.p, big, unc.n);
    let d_c = MatRef::from_column_major_slice(density, unc.n, unc.n);
    let d = p * d_c * p.transpose();
    let d_ll = &r * &d * r.transpose();
    let d_sl = &x * &d_ll;
    let d_ss = &d_sl * x.transpose();

    let plain = plain_contract(&unc.shells, [&to_vec(&d_ll), &to_vec(&d)]);
    let [ll, two] = plain.map(|(j, k)| (m(&j), m(&k)));
    let at_ll = scalar2e::contract(&unc.shells, &to_vec(&d_ll));
    let at_ss = scalar2e::contract(&unc.shells, &to_vec(&d_ss));
    let at_sl = scalar2e::contract(&unc.shells, &to_vec(&d_sl));
    let (g, h) = (Class::SsLl as usize, Class::SsSs as usize);

    let q = 0.25 / (c * c);
    let f_ll = &ll.0 + m(&at_ss[g].j_bra) * faer::Scale(q) - &ll.1 * faer::Scale(0.5);
    let f_ss = m(&at_ll[g].j) * faer::Scale(q) + m(&at_ss[h].j) * faer::Scale(q * q)
        - m(&at_ss[h].k) * faer::Scale(0.5 * q * q);
    let f_sl = m(&at_sl[g].k) * faer::Scale(-0.5 * q);
    let folded = &f_ll + f_sl.transpose() * &x + x.transpose() * &f_sl + x.transpose() * &f_ss * &x;
    let delta = r.transpose() * folded * &r - (&two.0 - &two.1 * faer::Scale(0.5));
    Ok(to_vec(&(p.transpose() * delta * p)))
}

/// The molecule's picture-change correction over `basis`'s AOs: on each
/// atom's diagonal block its element's [`block`] at the atom's SAD density
/// (`fb_stamps::sad_density`, the baked stamp of `fb_io::sad` when `basis`
/// is a compiled-in set, as [`crate::amfi::operator`] takes it), zero
/// between atoms. `nao × nao`, column-major, hartree, symmetric.
///
/// `basis` is placed over `molecule`'s atoms, in order.
///
/// # Errors
///
/// [`fb_stamps::sad_density`]'s (the basis is not placed over these atoms,
/// or an atomic SCF fails) and [`block`]'s.
#[debug_requires(c > 0.0, "c is a speed")]
pub fn correction(basis: &BasisSet, molecule: &Molecule, c: f64) -> Result<Vec<f64>> {
    let density = fb_stamps::sad_density(
        basis,
        molecule.atoms(),
        Some(fb_io::sad::builtin_sad_density),
    )?;
    correction_at(basis, molecule, &density, c)
}

/// [`correction`] at a given guess `density` (`nao × nao` column-major,
/// spin-summed): each atom's block is [`block`] at `density`'s diagonal
/// block on that atom, the first atom of each element standing for every
/// atom of it.
///
/// # Errors
///
/// [`block`]'s.
#[debug_requires(eq!(basis.natoms() as usize, molecule.atoms().len()), "basis is placed over the molecule's atoms")]
#[debug_requires(eq!(density.len(), (basis.nao_sphe() as usize).pow(2)), "density is nao × nao")]
#[debug_requires(c > 0.0, "c is a speed")]
pub fn correction_at(
    basis: &BasisSet,
    molecule: &Molecule,
    density: &[f64],
    c: f64,
) -> Result<Vec<f64>> {
    let nao = basis.nao_sphe() as usize;
    let mut out = vec![0.0; nao * nao];
    // Every atom of an element wears the same shells (`BasisStamp::place`),
    // so Z is the key.
    let mut blocks: Vec<(u8, Vec<f64>)> = Vec::new();
    for (a, atom) in (0..basis.natoms()).zip(molecule.atoms()) {
        let count = basis.atom_shell_count(a) as usize;
        if count == 0 {
            continue;
        }
        let first = basis.atom_shell_offset(a) as usize;
        let shells = &basis.shells()[first..first + count];
        let offset = basis.ao_offset_sphe(first as u32) as usize;
        let n = function_count(shells);
        let z = atom.element.z();
        let at = if let Some(i) = blocks.iter().position(|(e, _)| *e == z) {
            i
        } else {
            let d: Vec<f64> = (0..n * n)
                .map(|ij| density[(offset + ij % n) + nao * (offset + ij / n)])
                .collect();
            blocks.push((z, block(i32::from(z), shells, &d, c)?));
            blocks.len() - 1
        };
        let b = &blocks[at].1;
        for j in 0..n {
            for i in 0..n {
                out[(offset + i) + nao * (offset + j)] = b[i + n * j];
            }
        }
    }
    Ok(out)
}

/// `Σ (2l + 1)` over the shells.
fn function_count(shells: &[Shell]) -> usize {
    shells
        .iter()
        .map(|s| s.function_count_sphe() as usize)
        .sum()
}

/// The atom's distinct `(l, exponent)` primitives, l ascending, tightest
/// first (`molecules::uncontracted`'s order), and the contraction back.
struct Uncontracted {
    /// Each primitive at coefficient 1 over its normalized primitive, as
    /// [`atomic_x2c`] takes them.
    stamps: Vec<ShellStamp>,
    /// The same, primitive-normalized, at the atom's centre.
    shells: Vec<Shell>,
    /// The contracted function count.
    n: usize,
    /// `N × n` column-major: contracted function `ν` is `Σ_μ P(μ, ν) μ`.
    p: Vec<f64>,
}

impl Uncontracted {
    fn new(contracted: &[Shell]) -> Uncontracted {
        let mut pairs: Vec<(i32, f64)> = contracted
            .iter()
            .flat_map(|s| {
                s.primitives()
                    .iter()
                    .map(move |p| (s.angular_momentum(), p.exponent))
            })
            .collect();
        pairs.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
        pairs.dedup();
        let stamps: Vec<ShellStamp> = pairs
            .iter()
            .map(|&(l, exponent)| {
                ShellStamp::new(
                    l,
                    vec![Primitive {
                        exponent,
                        coefficient: 1.0,
                    }],
                )
            })
            .collect();
        let centre = contracted[0].center();
        let shells: Vec<Shell> = stamps
            .iter()
            .map(|s| s.primitive_normalized().place(centre))
            .collect();
        let mut firsts = Vec::with_capacity(shells.len());
        let mut at = 0;
        for s in &shells {
            firsts.push(at);
            at += s.function_count_sphe() as usize;
        }
        let (big, n) = (at, function_count(contracted));
        let mut p = vec![0.0; big * n];
        let mut col = 0;
        for shell in contracted {
            let l = shell.angular_momentum();
            let width = shell.function_count_sphe() as usize;
            for prim in shell.primitives() {
                let k = pairs
                    .iter()
                    .position(|&(lk, e)| lk == l && e == prim.exponent)
                    .unwrap_or_else(|| unreachable!("every primitive is listed"));
                let scale = prim.coefficient / shells[k].primitives()[0].coefficient;
                for m in 0..width {
                    p[(firsts[k] + m) + big * (col + m)] += scale;
                }
            }
            col += width;
        }
        Uncontracted {
            stamps,
            shells,
            n,
            p,
        }
    }
}

/// `m`'s elements, column-major.
fn to_vec(m: &Mat<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        out.extend(m.col(j).iter().copied());
    }
    out
}

/// `(J[A], K[A])` of the ordinary one-centre ERIs over `shells` (each one
/// primitive), for each density `A` (`n × n` column-major):
/// `J_μν = Σ_λσ (μν|λσ) A_λσ`, `K_μσ = Σ_νλ (μν|λσ) A_νλ`.
fn plain_contract(shells: &[Shell], densities: [&[f64]; 2]) -> [(Vec<f64>, Vec<f64>); 2] {
    let n = function_count(shells);
    let groups = Momentum::groups(shells);
    let top = groups.iter().map(|g| g.l).max().unwrap_or(0);
    let h: Vec<SolidHarmonics> = (0..=2 * top)
        .map(|k| SolidHarmonics::new(k as i32))
        .collect();
    // Every momentum pair's projections, `[la + (top + 1) lb]`.
    let pairs: Vec<Vec<Vec<f64>>> = (0..=top)
        .flat_map(|lb| (0..=top).map(move |la| (la, lb)))
        .map(|(la, lb)| projections(la, lb, &h))
        .collect();
    let mut quartets = Vec::new();
    for a in &groups {
        for b in &groups {
            for cc in &groups {
                for e in &groups {
                    if (a.l + b.l + cc.l + e.l).is_multiple_of(2) {
                        quartets.push([a, b, cc, e]);
                    }
                }
            }
        }
    }
    let zero = || vec![0.0; 4 * n * n];
    let sum = quartets
        .par_iter()
        .fold(zero, |mut acc, q| {
            let bra = &pairs[q[0].l + (top + 1) * q[1].l];
            let ket = &pairs[q[2].l + (top + 1) * q[3].l];
            plain_quartet(*q, bra, ket, |[mu, nu, la, si], v| {
                for (t, d) in densities.iter().enumerate() {
                    acc[(2 * t) * n * n + mu + n * nu] += v * d[la + n * si];
                    acc[(2 * t + 1) * n * n + mu + n * si] += v * d[nu + n * la];
                }
            });
            acc
        })
        .reduce(zero, |mut a, b| {
            for (x, y) in a.iter_mut().zip(&b) {
                *x += y;
            }
            a
        });
    let part = |i: usize| sum[i * n * n..(i + 1) * n * n].to_vec();
    [(part(0), part(1)), (part(2), part(3))]
}

/// One momentum quartet of the plain ERI: for every primitive quartet and
/// harmonic quartet, `f([μ, ν, λ, σ], (μν|λσ))`.
fn plain_quartet(
    [a, b, cc, e]: [&Momentum; 4],
    bra: &[Vec<f64>],
    ket: &[Vec<f64>],
    mut f: impl FnMut([usize; 4], f64),
) {
    let w = [a.l, b.l, cc.l, e.l].map(|l| 2 * l + 1);
    let (nab, ncd) = (w[0] * w[1], w[2] * w[3]);
    let (dab, dcd) = (a.l + b.l, cc.l + e.l);
    // The angular factor per K: G_K[ab + nab cd] = Σ_M B C.
    let angular: Vec<Option<Vec<f64>>> = (0..=dab.min(dcd))
        .map(|k| {
            let (bk, ck) = (&bra[k], &ket[k]);
            if bk.is_empty() || ck.is_empty() {
                return None;
            }
            let mut g = vec![0.0; nab * ncd];
            for m in 0..(2 * k) + 1 {
                for cd in 0..ncd {
                    let cv = ck[cd + ncd * m];
                    if cv == 0.0 {
                        continue;
                    }
                    for ab in 0..nab {
                        g[ab + nab * cd] += bk[ab + nab * m] * cv;
                    }
                }
            }
            Some(g)
        })
        .collect();
    let mut value = vec![0.0; nab * ncd];
    for (&fe, &(xe, ce)) in e.firsts.iter().zip(&e.primitives) {
        for (&fc, &(xc, c_c)) in cc.firsts.iter().zip(&cc.primitives) {
            for (&fb, &(xb, cb)) in b.firsts.iter().zip(&b.primitives) {
                for (&fa, &(xa, ca)) in a.firsts.iter().zip(&a.primitives) {
                    value.iter_mut().for_each(|v| *v = 0.0);
                    let coefficient = ca * cb * c_c * ce;
                    for (k, g) in angular.iter().enumerate() {
                        let Some(g) = g else { continue };
                        let r =
                            coefficient * radial(k, (dab - k) / 2, (dcd - k) / 2, xa + xb, xc + xe);
                        for (v, x) in value.iter_mut().zip(g) {
                            *v += r * x;
                        }
                    }
                    let mut it = value.iter();
                    for me in 0..w[3] {
                        for mc in 0..w[2] {
                            for mb in 0..w[1] {
                                for ma in 0..w[0] {
                                    let v = *it.next().unwrap_or_else(|| unreachable!("full"));
                                    if v != 0.0 {
                                        f([fa + ma, fb + mb, fc + mc, fe + me], v);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// One l's one-primitive shells: each shell's first function, exponent and
/// coefficient.
struct Momentum {
    l: usize,
    firsts: Vec<usize>,
    primitives: Vec<(f64, f64)>,
}

impl Momentum {
    fn groups(shells: &[Shell]) -> Vec<Momentum> {
        let mut out: Vec<Momentum> = Vec::new();
        let mut at = 0;
        for shell in shells {
            let l = shell.angular_momentum() as usize;
            let index = if let Some(i) = out.iter().position(|m| m.l == l) {
                i
            } else {
                out.push(Momentum {
                    l,
                    firsts: Vec::new(),
                    primitives: Vec::new(),
                });
                out.len() - 1
            };
            let prim = shell.primitives()[0];
            out[index].firsts.push(at);
            out[index]
                .primitives
                .push((prim.exponent, prim.coefficient));
            at += shell.function_count_sphe() as usize;
        }
        out
    }
}

/// Per K, the coefficients `B[ab + nab M]` of `r^{la+lb−K} S_KM` in every
/// harmonic product `S_a S_b` of momenta `la`, `lb` (`a` fastest); empty at
/// a K of the wrong parity.
fn projections(la: usize, lb: usize, h: &[SolidHarmonics]) -> Vec<Vec<f64>> {
    let (wa, wb) = (2 * la + 1, 2 * lb + 1);
    let nab = wa * wb;
    let degree = la + lb;
    let products: Vec<Poly> = (0..nab)
        .map(|ab| Poly::harmonic(&h[la], la, ab % wa).product(&Poly::harmonic(&h[lb], lb, ab / wa)))
        .collect();
    (0..=degree)
        .map(|k| {
            if (degree - k) % 2 == 1 {
                return Vec::new();
            }
            let mut out = vec![0.0; nab * (2 * k + 1)];
            for (ab, poly) in products.iter().enumerate() {
                for (m, v) in poly.project(k, &h[k]).into_iter().enumerate() {
                    out[ab + nab * m] = v;
                }
            }
            out
        })
        .collect()
}

/// A homogeneous polynomial of degree `d`: the coefficient of
/// `x^a y^b z^{d−a−b}` at `a (d+1) + b` (`scalar2e`'s, private there).
struct Poly {
    d: usize,
    c: Vec<f64>,
}

impl Poly {
    fn zero(d: usize) -> Poly {
        Poly {
            d,
            c: vec![0.0; (d + 1) * (d + 1)],
        }
    }

    fn at(&self, a: usize, b: usize) -> usize {
        (a * (self.d + 1)) + b
    }

    fn terms(&self) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
        (0..=self.d).flat_map(move |a| {
            (0..=self.d - a).filter_map(move |b| {
                let c = self.c[self.at(a, b)];
                (c != 0.0).then_some((a, b, c))
            })
        })
    }

    /// `S_lm`, `m` the harmonic's place `0..2l+1`.
    fn harmonic(h: &SolidHarmonics, l: usize, m: usize) -> Poly {
        let mut p = Poly::zero(l);
        for t in h.column(m) {
            let i = p.at(t.t, t.u);
            p.c[i] += t.c;
        }
        p
    }

    fn product(&self, other: &Poly) -> Poly {
        let mut out = Poly::zero(self.d + other.d);
        for (a, b, c) in self.terms() {
            for (a2, b2, c2) in other.terms() {
                let at = out.at(a + a2, b + b2);
                out.c[at] += c * c2;
            }
        }
        out
    }

    /// The coefficients `B_M`, `M = 0..2K+1`, of `r^{d−K} S_KM` in this:
    /// `(2K+1)/(4π) ∮ P S_KM dΩ`, with `∮ x^a y^b z^c dΩ =
    /// 4π (a−1)!! (b−1)!! (c−1)!! / (a+b+c+1)!!`, every power even.
    fn project(&self, k: usize, h: &SolidHarmonics) -> Vec<f64> {
        let degree = self.d + k;
        (0..(2 * k) + 1)
            .map(|m| {
                let mut sum = 0.0;
                for (a, b, c) in self.terms() {
                    for t in h.column(m) {
                        let x = a + t.t;
                        let y = b + t.u;
                        let z = degree - x - y;
                        if x % 2 == 1 || y % 2 == 1 || z % 2 == 1 {
                            continue;
                        }
                        sum += c
                            * t.c
                            * (double_factorial_odd(x as i32 - 1)
                                * double_factorial_odd(y as i32 - 1)
                                * double_factorial_odd(z as i32 - 1)
                                / double_factorial_odd(degree as i32 + 1));
                    }
                }
                (2 * k + 1) as f64 * sum
            })
            .collect()
    }
}

/// The Coulomb integral of `r^{2i} S_KM e^{−p r²}` with
/// `r^{2j} S_KM e^{−q r²}` (`fb_stamps::one_center`'s, crate-private
/// there; `scalar2e`'s copy is private too).
fn radial(k: usize, i: usize, j: usize, p: f64, q: f64) -> f64 {
    let s = k as f64 + 0.5;
    let rising = |n: usize| (0..n).map(|t| s + t as f64).product::<f64>();
    let sum_pq = p + q;
    let mut sum = 0.0;
    for a in 0..=i {
        for b in 0..=j {
            let (da, db) = (i - a, j - b);
            sum += (factorial(i as i32) / factorial(da as i32))
                * (factorial(j as i32) / factorial(db as i32))
                * rising(da + db)
                * p.powi(-1 - a as i32)
                * q.powi(-1 - b as i32)
                * sum_pq.powf(-s - (da + db) as f64);
        }
    }
    let constant = 2.0 * PI.powf(2.5) * double_factorial_odd(2 * k as i32 - 1)
        / (2.0_f64.powi(k as i32) * (2 * k + 1) as f64);
    constant * sum
}
