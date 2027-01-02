//! The host's part of the levers: what a solve reads from `.npy`, the
//! start from the columns already solved, the preconditioner's diagonals,
//! and the DIIS system's pivots.

use std::path::Path;

use fb_cc::ccsd::iteration::Cut;
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::lower_index;
use fb_io::npy::{read_npy_c_into, read_npy_shape};
use rayon::prelude::*;

/// The files `xi` writes, read back.
pub struct Input {
    pub cut: Cut,
    pub eps: Vec<f64>,
    /// The MO store's `[oo, vo, vv]`, a row an aux function.
    pub store: [Vec<f64>; 3],
    pub t1: Vec<f64>,
    pub t2: Vec<f64>,
    /// ξ^x, a column after the other.
    pub xi: Vec<f64>,
}

/// The array `file`, C order, and its shape.
pub fn read(file: &Path) -> Result<(Vec<usize>, Vec<f64>)> {
    let shape = read_npy_shape(file)?;
    let mut data = vec![0.0; shape.iter().product()];
    read_npy_c_into(file, &shape, &mut data)?;
    Ok((shape, data))
}

impl Input {
    pub fn read(dir: &Path) -> Result<Input> {
        let array = |name: &str| read(&dir.join(name));
        let (_, eps) = array("epsilon.npy")?;
        let (ov, t1) = array("t1.npy")?;
        let (oo_shape, oo) = array("b_oo.npy")?;
        let (_, vo) = array("b_vo.npy")?;
        let (_, vv) = array("b_vv.npy")?;
        let (_, t2) = array("t2.npy")?;
        let (_, xi) = array("xi.npy")?;
        let (o, v) = (ov[0], ov[1]);
        let cut = Cut::extents(oo_shape[0], (eps.len() - o - v, o, v))
            .ok_or_else(|| Error::config("past the extents"))?;
        Ok(Input {
            cut,
            eps,
            store: [oo, vo, vv],
            t1,
            t2,
            xi,
        })
    }

    /// `1 / D` of every amplitude, `D = ε_a + ε_b − ε_i − ε_j` and `ε_a −
    /// ε_i`, in the amplitudes' layout.
    pub fn inverse_d(&self) -> Vec<f64> {
        self.inverse(&Diagonal::default())
    }

    /// `1 / D′`, D with `of`'s terms.
    pub fn inverse(&self, of: &Diagonal) -> Vec<f64> {
        let (f, o, v) = (self.cut.f, self.cut.o, self.cut.v);
        let mut e_o = self.eps[f..f + o].to_vec();
        let mut e_v = self.eps[f + o..].to_vec();
        let b = Blocks::new(self);
        if of.phi {
            let (phi_o, phi_v) = b.phi(self);
            e_o.iter_mut().zip(phi_o).for_each(|(e, p)| *e += p);
            e_v.iter_mut().zip(phi_v).for_each(|(e, p)| *e -= p);
        }
        let (j, k) = (
            f64::from(u8::from(of.coulomb)),
            f64::from(u8::from(of.exchange)),
        );
        let (vvvv, oooo) = (products(&b.vv, v, &b.vv, v), products(&b.oo, o, &b.oo, o));
        let (oovv, ovov) = (products(&b.oo, o, &b.vv, v), b.exchange(o, v));
        // A particle and its hole: attraction, and the exchange 2 (ia|ia).
        let pair = |i: usize, a: usize| -j * oovv[i * v + a];
        let ring = |i: usize, a: usize| 2.0 * k * ovov[i * v + a];
        let mut out = vec![0.0; self.cut.column()];
        let (d2, d1) = out.split_at_mut(self.cut.l2());
        d2.par_chunks_mut(v * v).enumerate().for_each(|(ij, d)| {
            let (i, l) = (ij / o, ij % o);
            for a in 0..v {
                for c in 0..v {
                    let one = e_v[a] + e_v[c] - e_o[i] - e_o[l];
                    let two = j * (vvvv[a * v + c] + oooo[i * o + l])
                        + pair(i, a)
                        + pair(l, c)
                        + pair(i, c)
                        + pair(l, a)
                        + ring(i, a)
                        + ring(l, c);
                    d[a * v + c] = 1.0 / (one + two);
                }
            }
        });
        for i in 0..o {
            for a in 0..v {
                d1[i * v + a] = 1.0 / (e_v[a] - e_o[i] + pair(i, a) + ring(i, a));
            }
        }
        out
    }

    /// The singlet particle-hole block over the active orbitals,
    ///
    /// ```text
    /// M_ia,kc = (ε_a − ε_i) δ_ik δ_ac + 2 (ia|kc) − (ik|ac)
    /// ```
    ///
    /// `o v × o v` and symmetric: A's singles block at t = 0, and on the
    /// doubles as the matrix `R_ia,jb`, `M R + R M` is D's term with the
    /// whole of its rings of the direct pairs.
    pub fn particle_hole(&self) -> Vec<f64> {
        let (q, f, o, v) = (self.cut.q, self.cut.f, self.cut.o, self.cut.v);
        let [oo, _, vv] = &self.store;
        let (n_oo, n_vv) = (oo.len() / q, vv.len() / q);
        let b = Blocks::new(self);
        // B_Q,ac, a row a pair (a, c).
        let b_vv: Vec<f64> = (0..v * v * q)
            .into_par_iter()
            .map(|x| vv[(x % q) * n_vv + lower_index_of(x / q / v, x / q % v)])
            .collect();
        let b_oo: Vec<f64> = (0..o * o * q)
            .map(|x| oo[(x % q) * n_oo + lower_index_of(f + x / q / o, f + x / q % o)])
            .collect();
        let mut out = vec![0.0; (o * v) * (o * v)];
        out.par_chunks_mut(o * v).enumerate().for_each(|(ia, row)| {
            let (i, a) = (ia / v, ia % v);
            let left = &b.ov[ia * q..][..q];
            for (kc, m) in row.iter_mut().enumerate() {
                let (k, c) = (kc / v, kc % v);
                *m = 2.0 * dot(left, &b.ov[kc * q..][..q])
                    - dot(&b_oo[(i * o + k) * q..][..q], &b_vv[(a * v + c) * q..][..q]);
            }
            row[ia] += self.eps[f + o + a] - self.eps[f + i];
        });
        out
    }
}

/// `lower_index` of a pair in either order.
fn lower_index_of(p: usize, q: usize) -> usize {
    lower_index(p.max(q), p.min(q))
}

/// The terms of A's diagonal a preconditioner takes beside D's.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Diagonal {
    /// Φ's diagonal: `F′ = F ∓ Φ`, the correlation's part of the dressed
    /// Fock matrix.
    pub phi: bool,
    /// `(aa|bb) + (ii|jj)` less the four particle-hole attractions
    /// `(ii|aa)`; on the singles `−(ii|aa)`.
    pub coulomb: bool,
    /// The rings' `2 (ia|ia) + 2 (jb|jb)`; on the singles `2 (ia|ia)`.
    pub exchange: bool,
}

/// B's diagonals `B_Q,ii` and `B_Q,aa` and its `B_Q,ia`, a row an orbital
/// or a pair, over the active orbitals.
struct Blocks {
    q: usize,
    oo: Vec<f64>,
    vv: Vec<f64>,
    ov: Vec<f64>,
}

impl Blocks {
    fn new(of: &Input) -> Blocks {
        let (q, f, o, v) = (of.cut.q, of.cut.f, of.cut.o, of.cut.v);
        let [oo, vo, vv] = &of.store;
        let n_oo = oo.len() / q;
        let (n_vo, n_vv) = (vo.len() / q, vv.len() / q);
        let rows = |n: usize, at: &(dyn Fn(usize, usize) -> f64 + Sync)| -> Vec<f64> {
            (0..n * q).map(|x| at(x / q, x % q)).collect()
        };
        Blocks {
            q,
            oo: rows(o, &|i, r| oo[r * n_oo + lower_index(f + i, f + i)]),
            vv: rows(v, &|a, r| vv[r * n_vv + lower_index(a, a)]),
            ov: rows(o * v, &|ia, r| vo[r * n_vo + ia % v + v * (f + ia / v)]),
        }
    }

    /// `(ia|ia)`.
    fn exchange(&self, o: usize, v: usize) -> Vec<f64> {
        (0..o * v)
            .map(|ia| self.ov[ia * self.q..][..self.q].iter().map(|x| x * x).sum())
            .collect()
    }

    /// The diagonals of `Φ_bc = Σ_kld u_kl^bd (kc|ld)` and `Φ_kj = Σ_lcd
    /// u_lj^cd (kd|lc)`, `u = 2 t2 − t2ᵀ`, `(occupied, virtual)`.
    fn phi(&self, of: &Input) -> (Vec<f64>, Vec<f64>) {
        let (o, v, q) = (of.cut.o, of.cut.v, self.q);
        let parts: Vec<(Vec<f64>, Vec<f64>)> = (0..o * v)
            .into_par_iter()
            .map(|kb| {
                let (k, b) = (kb / v, kb % v);
                let row = &self.ov[kb * q..][..q];
                let (mut p_o, mut p_v) = (vec![0.0; o], vec![0.0; v]);
                for l in 0..o {
                    let t = &of.t2[(k * o + l) * v * v..][..v * v];
                    for d in 0..v {
                        let other = &self.ov[(l * v + d) * q..][..q];
                        let g: f64 = row.iter().zip(other).map(|(x, y)| x * y).sum();
                        let x = (2.0 * t[b * v + d] - t[d * v + b]) * g;
                        p_v[b] += x;
                        p_o[k] += x;
                    }
                }
                (p_o, p_v)
            })
            .collect();
        let mut sum = (vec![0.0; o], vec![0.0; v]);
        for (p_o, p_v) in parts {
            sum.0.iter_mut().zip(p_o).for_each(|(s, p)| *s += p);
            sum.1.iter_mut().zip(p_v).for_each(|(s, p)| *s += p);
        }
        sum
    }
}

/// `x yᵀ` of the rows of x and y, `n × m`.
fn products(x: &[f64], n: usize, y: &[f64], m: usize) -> Vec<f64> {
    let q = x.len() / n;
    (0..n * m)
        .map(|at| {
            let (i, j) = (at / m, at % m);
            dot(&x[i * q..][..q], &y[j * q..][..q])
        })
        .collect()
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

/// The columns already solved, for a start.
///
/// With `A t_j = −ξ_j`, `t⁰ = Σ_j c_j t_j` leaves the residual `A t⁰ + ξ =
/// ξ − Σ_j c_j ξ_j`, so the c that make it least in `‖D⁻¹ r‖` take the
/// columns' dots and no sigma.
pub struct Donors<'a> {
    d_inv: &'a [f64],
    /// ξ_j and t_j of each column kept.
    columns: Vec<(&'a [f64], Vec<f64>)>,
    /// `⟨D⁻¹ ξ_i, D⁻¹ ξ_j⟩`'s lower triangle in packed rows.
    gram: Vec<f64>,
}

/// A start: t⁰, the residual it leaves by the donors' equations, and that
/// residual's norm over ξ's, both in `D⁻¹`.
pub struct Guess {
    pub t: Vec<f64>,
    pub r: Vec<f64>,
    pub left: f64,
    dots: Vec<f64>,
}

impl<'a> Donors<'a> {
    pub fn new(d_inv: &'a [f64]) -> Donors<'a> {
        Donors {
            d_inv,
            columns: Vec::new(),
            gram: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.columns.len()
    }

    fn metric(&self, x: &[f64], y: &[f64]) -> f64 {
        const RUN: usize = 1 << 14;
        (x.par_chunks(RUN))
            .zip(y.par_chunks(RUN))
            .zip(self.d_inv.par_chunks(RUN))
            .map(|((x, y), d)| {
                let run = x.iter().zip(y).zip(d);
                run.map(|((x, y), d)| x * y * d * d).sum::<f64>()
            })
            .collect::<Vec<f64>>()
            .iter()
            .sum()
    }

    /// The start of `xi`; of no donor, t⁰ = 0.
    pub fn guess(&self, xi: &[f64]) -> Guess {
        let dots: Vec<f64> = (self.columns.iter())
            .map(|(other, _)| self.metric(xi, other))
            .collect();
        let c = solve_lower(&self.gram, &dots);
        let (mut t, mut r) = (vec![0.0; xi.len()], xi.to_vec());
        for (c, (other, solved)) in c.iter().zip(&self.columns) {
            t.par_iter_mut().zip(solved).for_each(|(t, s)| *t += c * s);
            r.par_iter_mut().zip(*other).for_each(|(r, x)| *r -= c * x);
        }
        let left = (self.metric(&r, &r) / self.metric(xi, xi)).sqrt();
        Guess { t, r, left, dots }
    }

    /// The solved column kept, unless the donors span it already: with it
    /// their Gram would be singular.
    pub fn keep(&mut self, xi: &'a [f64], guess: &Guess, t: &[f64]) {
        if guess.left > 1e-6 {
            self.gram.extend(&guess.dots);
            self.gram.push(self.metric(xi, xi));
            self.columns.push((xi, t.to_vec()));
        }
    }
}

/// `G⁻¹ b` by Cholesky, G's lower triangle in packed rows.
fn solve_lower(g: &[f64], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let (mut l, mut x) = (g.to_vec(), b.to_vec());
    for i in 0..n {
        for j in 0..=i {
            let sum: f64 = (0..j)
                .map(|k| l[lower_index(i, k)] * l[lower_index(j, k)])
                .sum();
            let y = l[lower_index(i, j)] - sum;
            l[lower_index(i, j)] = if i == j {
                y.sqrt()
            } else {
                y / l[lower_index(j, j)]
            };
        }
        let sum: f64 = (0..i).map(|k| l[lower_index(i, k)] * x[k]).sum();
        x[i] = (x[i] - sum) / l[lower_index(i, i)];
    }
    for i in (0..n).rev() {
        let sum: f64 = (i + 1..n).map(|k| l[lower_index(k, i)] * x[k]).sum();
        x[i] = (x[i] - sum) / l[lower_index(i, i)];
    }
    x
}

/// The least pivot of the bordered DIIS system of the first `m` columns of
/// `gram` at leading dimension `ld`, by `diis_solve.cu`'s elimination
/// carried past its 1e-14 test: of the Gram as it is, and with every
/// update scaled to unit norm.
pub fn pivots(gram: &[f64], m: usize, ld: usize) -> [f64; 2] {
    let norms: Vec<f64> = (0..m).map(|i| gram[i * ld + i].sqrt()).collect();
    [false, true].map(|unit| {
        let dim = m + 1;
        let mut b = vec![-1.0; dim * dim];
        b[dim * dim - 1] = 0.0;
        for i in 0..m {
            for j in 0..m {
                let scale = if unit { norms[i] * norms[j] } else { 1.0 };
                b[i * dim + j] = gram[i.min(j) * ld + i.max(j)] / scale;
            }
        }
        let mut least = f64::INFINITY;
        for col in 0..dim {
            let at = |b: &[f64], r: usize| b[r * dim + col].abs();
            let pivot = (col..dim)
                .max_by(|&x, &y| at(&b, x).total_cmp(&at(&b, y)))
                .expect("a row is left");
            least = least.min(at(&b, pivot));
            for j in 0..dim {
                b.swap(col * dim + j, pivot * dim + j);
            }
            for r in (0..dim).filter(|&r| r != col) {
                let factor = b[r * dim + col] / b[col * dim + col];
                for j in col..dim {
                    b[r * dim + j] -= factor * b[col * dim + j];
                }
            }
        }
        least
    })
}
