//! The oracle: closed-shell T1-dressed DF-CCSD over dense arrays, in any
//! orthonormal occupied and virtual orbitals (#5733). Nothing assumes a
//! diagonal Fock block. `notes/equations.md` has the equations; each named
//! term of the residual is one function here, and the PNO-basis modules are
//! checked against it term by term.
//!
//! - [`Integrals`]: `B^K_pq` and `F_pq` over occupied then virtual orbitals,
//!   and [`dress`], the same with the singles folded in;
//! - [`fock_term`], [`ladder_term`], [`ring_term`]: the doubles residual's
//!   three parts, and [`singles_residual`]; each reads **dressed**
//!   integrals and the amplitudes;
//! - [`residuals`], [`energy`], [`solve`]: assembled over undressed ones.
//!
//! Unoptimized on purpose: it runs on `h2o`, `h2o_dimer` and `butane`.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_dlpno_mp2::eri3::Eri3;
use fb_dlpno_mp2::molecules::TestMolecule;
use fb_dlpno_mp2::residual::extrapolate;
use rayon::prelude::*;

use crate::linalg::{cholesky, matmul, par_matmul, solve_lower, transposed, unpack_lower};

/// A block of orbitals: the occupied or the virtual ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Block {
    /// The `o` valence occupied orbitals.
    Occ,
    /// The `v` virtual orbitals.
    Vir,
}

/// Fitted three-index integrals and a Fock matrix over `n = o + v`
/// orthonormal orbitals, the occupied first. In a dressed set the first
/// orbital index is the creation operator's and the second the
/// annihilation operator's, and neither array is symmetric in them.
#[derive(Clone, Debug)]
pub struct Integrals {
    /// Fitting functions.
    pub naux: usize,
    /// Occupied orbitals.
    pub o: usize,
    /// Virtual orbitals.
    pub v: usize,
    /// `B^K_pq = Σ_L (L⁻¹)_KL (L|pq)` at `K + naux (p + n q)`, so
    /// `(pq|rs) = Σ_K B^K_pq B^K_rs`.
    pub b: Vec<f64>,
    /// `F_pq` at `p + n q`, hartree.
    pub fock: Vec<f64>,
}

impl Integrals {
    /// The undressed integrals of `molecule` over the orbitals `c_occ`
    /// (`nao × o`) and `c_vir` (`nao × v`), fitted with the whole aux set,
    /// with the Fock blocks `fock_occ` (`o × o`) and `fock_vir` (`v × v`)
    /// and a zero occupied–virtual block (Brillouin's theorem: the orbitals
    /// span the SCF's occupied and virtual spaces).
    ///
    /// # Errors
    ///
    /// A basis that cannot be read, or a metric that is not positive
    /// definite.
    #[debug_requires(eq!(c_occ.len() * fock_vir.len().isqrt(), c_vir.len() * fock_occ.len().isqrt()), "both coefficient blocks are over the same AOs")]
    pub fn new(
        molecule: &TestMolecule,
        c_occ: &[f64],
        c_vir: &[f64],
        fock_occ: &[f64],
        fock_vir: &[f64],
    ) -> Result<Integrals> {
        let (basis, aux) = (molecule.basis()?, molecule.aux_basis()?);
        let eri = Eri3::new(&basis, &aux);
        let (nao, naux) = (eri.nao(), eri.naux());
        let (o, v) = (c_occ.len() / nao, c_vir.len() / nao);
        let n = o + v;
        let c = [c_occ, c_vir].concat();
        let ao = eri.dense();
        // (pq|K), one K at a time.
        let mo: Vec<f64> = ao
            .par_chunks_exact(nao * nao)
            .flat_map_iter(|block| {
                let half = matmul(block, (nao, nao), false, &c, (nao, n), false);
                matmul(&c, (nao, n), true, &half, (nao, n), false)
            })
            .collect();
        let mut b = transposed(&mo, (n * n, naux));
        let metric = unpack_lower(naux, &fb_integrals_host::df_metric::metric(&aux));
        let l = cholesky(&metric, naux)?;
        b.par_chunks_mut(naux * n)
            .for_each(|columns| solve_lower(&l, naux, false, columns));
        let mut fock = vec![0.0; n * n];
        for (block, size, at) in [(fock_occ, o, 0), (fock_vir, v, o)] {
            for q in 0..size {
                for p in 0..size {
                    fock[(p + at) + n * (q + at)] = block[p + size * q];
                }
            }
        }
        Ok(Integrals {
            naux,
            o,
            v,
            b,
            fock,
        })
    }

    /// Every orbital, `o + v`.
    #[must_use]
    pub fn n(&self) -> usize {
        self.o + self.v
    }

    /// The orbitals of `block`: the first and the count.
    fn range(&self, block: Block) -> (usize, usize) {
        match block {
            Block::Occ => (0, self.o),
            Block::Vir => (self.o, self.v),
        }
    }

    /// `B^K_pq`, p in `p`, q in `q`, at `K + naux (p + n_p q)`.
    #[must_use]
    pub fn b_block(&self, p: Block, q: Block) -> Vec<f64> {
        let ((p0, np), (q0, nq)) = (self.range(p), self.range(q));
        let mut out = Vec::with_capacity(self.naux * np * nq);
        for q in q0..q0 + nq {
            let at = self.naux * (p0 + self.n() * q);
            out.extend_from_slice(&self.b[at..at + self.naux * np]);
        }
        out
    }

    /// `F_pq`, p in `p`, q in `q`, at `p + n_p q`.
    #[must_use]
    pub fn fock_block(&self, p: Block, q: Block) -> Vec<f64> {
        let ((p0, np), (q0, nq)) = (self.range(p), self.range(q));
        let mut out = Vec::with_capacity(np * nq);
        for q in q0..q0 + nq {
            let at = p0 + self.n() * q;
            out.extend_from_slice(&self.fock[at..at + np]);
        }
        out
    }

    /// `(pq|rs)` at `(p + n_p q) + n_p n_q (r + n_r s)`.
    #[must_use]
    pub fn four_index(&self, [p, q, r, s]: [Block; 4]) -> Vec<f64> {
        let (left, right) = (self.b_block(p, q), self.b_block(r, s));
        let k = self.naux;
        par_matmul(
            &left,
            (k, left.len() / k),
            true,
            &right,
            (k, right.len() / k),
        )
    }

    /// `X_pp' Y_qq' (·)_p'q'` of both arrays, `x` and `y` `n × n`: the
    /// first index transformed by `x`, the second by `y`.
    #[must_use]
    fn transformed(&self, x: &[f64], y: &[f64]) -> Integrals {
        let n = self.n();
        let (d, k) = ((n, n), self.naux);
        let y_t = transposed(y, d);
        let half = par_matmul(&self.b, (k * n, n), false, &y_t, d);
        let x_t = transposed(x, d);
        let b = half
            .par_chunks_exact(k * n)
            .flat_map_iter(|slice| matmul(slice, (k, n), false, &x_t, d, false))
            .collect();
        let f = matmul(&self.fock, d, false, &y_t, d, false);
        Integrals {
            b,
            fock: matmul(x, d, false, &f, d, false),
            ..*self
        }
    }

    /// The same integrals in rotated orbitals: new occupied orbital i is
    /// `Σ_k k u_occ[k, i]`, new virtual a `Σ_c c u_vir[c, a]`, both
    /// orthogonal.
    #[debug_requires(eq!(u_occ.len(), self.o * self.o), "u_occ is o × o")]
    #[debug_requires(eq!(u_vir.len(), self.v * self.v), "u_vir is v × v")]
    #[must_use]
    pub fn rotated(&self, u_occ: &[f64], u_vir: &[f64]) -> Integrals {
        let (o, v, n) = (self.o, self.v, self.n());
        let mut x = vec![0.0; n * n];
        for k in 0..o {
            (0..o).for_each(|i| x[i + n * k] = u_occ[k + o * i]);
        }
        for c in 0..v {
            (0..v).for_each(|a| x[(o + a) + n * (o + c)] = u_vir[c + v * a]);
        }
        self.transformed(&x, &x)
    }
}

/// Closed-shell singles and doubles amplitudes, or residuals.
#[derive(Clone, Debug)]
pub struct Amplitudes {
    /// Occupied orbitals.
    pub o: usize,
    /// Virtual orbitals.
    pub v: usize,
    /// `t_i^a` at `a + v i`.
    pub t1: Vec<f64>,
    /// `t_ij^ab` at `a + v (b + v (i + o j))`: one `v × v` block per
    /// ordered pair, `t_ij^ab = t_ji^ba`.
    pub t2: Vec<f64>,
}

impl Amplitudes {
    /// The golden's arrays, `t1[i, a]` and `t2[i, j, a, b]` with the first
    /// index fastest.
    #[debug_requires(eq!(t1.len(), o * v), "t1 is o × v")]
    #[debug_requires(eq!(t2.len(), o * o * v * v), "t2 is o × o × v × v")]
    #[must_use]
    pub fn from_golden(o: usize, v: usize, t1: &[f64], t2: &[f64]) -> Amplitudes {
        Amplitudes {
            o,
            v,
            t1: transposed(t1, (o, v)),
            t2: transposed(t2, (o * o, v * v)),
        }
    }

    /// The block `t_ij`, `v × v`, a (i's) fastest.
    #[must_use]
    pub fn pair(&self, i: usize, j: usize) -> &[f64] {
        let vv = self.v * self.v;
        &self.t2[vv * (i + self.o * j)..][..vv]
    }

    /// The amplitudes in the rotated orbitals of [`Integrals::rotated`].
    #[must_use]
    pub fn rotated(&self, u_occ: &[f64], u_vir: &[f64]) -> Amplitudes {
        let (o, v) = (self.o, self.v);
        let half = matmul(u_vir, (v, v), true, &self.t1, (v, o), false);
        let t1 = matmul(&half, (v, o), false, u_occ, (o, o), false);
        let virtuals: Vec<f64> = self
            .t2
            .par_chunks_exact(v * v)
            .flat_map_iter(|t| {
                let half = matmul(t, (v, v), false, u_vir, (v, v), false);
                matmul(u_vir, (v, v), true, &half, (v, v), false)
            })
            .collect();
        // j is the slowest index; i is made so by a transposition.
        let vv = v * v;
        let j = par_matmul(&virtuals, (vv * o, o), false, u_occ, (o, o));
        let mut t2 = vec![0.0; j.len()];
        for (out, block) in t2.chunks_exact_mut(vv * o).zip(j.chunks_exact(vv * o)) {
            out.copy_from_slice(&matmul(block, (vv, o), false, u_occ, (o, o), false));
        }
        Amplitudes { o, v, t1, t2 }
    }
}

/// `integrals` dressed by the singles `t1` (`a + v i`): the T1-transformed
/// `B̃` and `F̃` (`notes/equations.md`, "The dressing"), the Fock matrix
/// first given its singles-dependent part.
#[debug_requires(eq!(t1.len(), integrals.o * integrals.v), "t1 is v × o")]
#[must_use]
pub fn dress(integrals: &Integrals, t1: &[f64]) -> Integrals {
    let (o, v, k) = (integrals.o, integrals.v, integrals.naux);
    let n = o + v;
    // The Coulomb part: 2 (pq|kc) t_k^c.
    let ov = integrals.b_block(Block::Occ, Block::Vir);
    let t1_ov = transposed(t1, (v, o));
    let mut j = matmul(&ov, (k, o * v), false, &t1_ov, (o * v, 1), false);
    j.iter_mut().for_each(|x| *x *= 2.0);
    let coulomb = matmul(&integrals.b, (k, n * n), true, &j, (k, 1), false);
    // The exchange part: (pc|kq) t_k^c, W^K_pk = B^K_pc t_k^c.
    let b_pc = &integrals.b[k * n * o..];
    let w = par_matmul(b_pc, (k * n, v), false, t1, (v, o));
    let mut exchange = vec![0.0; n * n];
    for m in 0..o {
        let w_m = &w[k * n * m..k * n * (m + 1)];
        let b_m: Vec<f64> = (0..n)
            .flat_map(|q| integrals.b[k * (m + n * q)..k * (m + n * q + 1)].iter())
            .copied()
            .collect();
        let term = matmul(w_m, (k, n), true, &b_m, (k, n), false);
        exchange.iter_mut().zip(&term).for_each(|(x, y)| *x += y);
    }
    let fock = integrals
        .fock
        .iter()
        .zip(coulomb.iter().zip(&exchange))
        .map(|(f, (c, x))| f + c - x)
        .collect();
    // X = 1 − t1 on the creation index, Y = 1 + t1ᵀ on the annihilation one.
    let identity = |p: usize| if p.is_multiple_of(n + 1) { 1.0 } else { 0.0 };
    let mut x: Vec<f64> = (0..n * n).map(identity).collect();
    let mut y = x.clone();
    for i in 0..o {
        for a in 0..v {
            x[(o + a) + n * i] = -t1[a + v * i];
            y[i + n * (o + a)] = t1[a + v * i];
        }
    }
    Integrals {
        fock,
        ..integrals.clone()
    }
    .transformed(&x, &y)
}

/// A doubles array as the matrix `M[(a, i), (b, j)]`, `(a, i) = a + v i`,
/// from the pair-block layout of [`Amplitudes::t2`].
fn to_matrix(blocks: &[f64], o: usize, v: usize) -> Vec<f64> {
    let mut out = vec![0.0; blocks.len()];
    for j in 0..o {
        for i in 0..o {
            for b in 0..v {
                let from = v * (b + v * (i + o * j));
                let to = v * (i + o * (b + v * j));
                out[to..to + v].copy_from_slice(&blocks[from..from + v]);
            }
        }
    }
    out
}

/// [`to_matrix`]'s inverse.
fn to_blocks(matrix: &[f64], o: usize, v: usize) -> Vec<f64> {
    let mut out = vec![0.0; matrix.len()];
    for j in 0..o {
        for i in 0..o {
            for b in 0..v {
                let to = v * (b + v * (i + o * j));
                let from = v * (i + o * (b + v * j));
                out[to..to + v].copy_from_slice(&matrix[from..from + v]);
            }
        }
    }
    out
}

/// `M[(a, j), (b, i)]` of the matrix `M[(a, i), (b, j)]`.
fn exchanged(m: &[f64], o: usize, v: usize) -> Vec<f64> {
    let ov = o * v;
    let mut out = vec![0.0; m.len()];
    for j in 0..o {
        for b in 0..v {
            for i in 0..o {
                let to = v * i + ov * (b + v * j);
                let from = v * j + ov * (b + v * i);
                out[to..to + v].copy_from_slice(&m[from..from + v]);
            }
        }
    }
    out
}

/// `x a + y b`, elementwise.
fn combination(x: f64, a: &[f64], y: f64, b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| x * a + y * b).collect()
}

/// `(ia|jb)` as the matrix `[(a, i), (b, j)]`; no dressing changes it.
fn exchange_matrix(d: &Integrals) -> Vec<f64> {
    let (o, v, k) = (d.o, d.v, d.naux);
    let ov = d.b_block(Block::Occ, Block::Vir);
    let mut vo = Vec::with_capacity(ov.len());
    for i in 0..o {
        for a in 0..v {
            vo.extend_from_slice(&ov[k * (i + o * a)..][..k]);
        }
    }
    par_matmul(&vo, (k, o * v), true, &vo, (k, o * v))
}

/// The term `fock` of the doubles residual at dressed integrals `d`, in
/// [`Amplitudes::t2`]'s layout: `(ai|bj)`, the two one-index contractions
/// with `F̃` and its T2-dependent parts, and the hole–hole ladder.
#[debug_requires(eq!([t.o, t.v], [d.o, d.v]), "the amplitudes are over the integrals' orbitals")]
#[must_use]
pub fn fock_term(d: &Integrals, t: &Amplitudes) -> Vec<f64> {
    use Block::{Occ, Vir};
    let (o, v) = (d.o, d.v);
    let (vv, ov) = (v * v, o * v);
    let k = exchange_matrix(d);
    let t_mat = to_matrix(&t.t2, o, v);
    let u = combination(2.0, &t_mat, -1.0, &exchanged(&t_mat, o, v));
    // A_bc = F̃_bc − Σ_k (U K)[(b, k), (c, k)] and
    // G_kj = F̃_kj + Σ_d (K U)[(d, k), (d, j)].
    let uk = par_matmul(&u, (ov, ov), false, &k, (ov, ov));
    let ku = par_matmul(&k, (ov, ov), false, &u, (ov, ov));
    let mut f_vv = d.fock_block(Vir, Vir);
    let mut f_oo = d.fock_block(Occ, Occ);
    for m in 0..o {
        for c in 0..v {
            for b in 0..v {
                f_vv[b + v * c] -= uk[(b + v * m) + ov * (c + v * m)];
            }
        }
    }
    for j in 0..o {
        for m in 0..o {
            for c in 0..v {
                f_oo[m + o * j] += ku[(c + v * m) + ov * (c + v * j)];
            }
        }
    }
    // E_ij^ab = t_ij^ac A_bc − t_ik^ab G_kj, then + (ai) ↔ (bj).
    let f_vv_t = transposed(&f_vv, (v, v));
    let mut e: Vec<f64> =
        t.t2.par_chunks_exact(vv)
            .flat_map_iter(|t| matmul(t, (v, v), false, &f_vv_t, (v, v), false))
            .collect();
    let hole = par_matmul(&t.t2, (vv * o, o), false, &f_oo, (o, o));
    e.iter_mut().zip(&hole).for_each(|(x, y)| *x -= y);
    let mut out = plus_partner(&e, o, v);
    // (ai|bj), in blocks.
    let vo = d.b_block(Vir, Occ);
    let driving = par_matmul(&vo, (d.naux, ov), true, &vo, (d.naux, ov));
    let driving = to_blocks(&driving, o, v);
    out.iter_mut().zip(&driving).for_each(|(x, y)| *x += y);
    // Σ_kl t_kl^ab W_kl,ij, W = (ki|lj) + Σ_cd t_ij^cd (kc|ld).
    let k_blocks = to_blocks(&k, o, v);
    let mut w = par_matmul(&k_blocks, (vv, o * o), true, &t.t2, (vv, o * o));
    let oooo = d.four_index([Occ; 4]);
    for j in 0..o {
        for i in 0..o {
            for l in 0..o {
                for m in 0..o {
                    w[(m + o * l) + o * o * (i + o * j)] += oooo[(m + o * i) + o * o * (l + o * j)];
                }
            }
        }
    }
    let ladder = par_matmul(&t.t2, (vv, o * o), false, &w, (o * o, o * o));
    out.iter_mut().zip(&ladder).for_each(|(x, y)| *x += y);
    out
}

/// `X_ij^ab + X_ji^ba` of an array in [`Amplitudes::t2`]'s layout.
fn plus_partner(x: &[f64], o: usize, v: usize) -> Vec<f64> {
    let vv = v * v;
    let mut out = x.to_vec();
    for j in 0..o {
        for i in 0..o {
            let partner = transposed(&x[vv * (j + o * i)..][..vv], (v, v));
            out[vv * (i + o * j)..][..vv]
                .iter_mut()
                .zip(&partner)
                .for_each(|(x, y)| *x += y);
        }
    }
    out
}

/// The term `ladder` of the doubles residual at dressed integrals `d`:
/// `Σ_cd t_ij^cd (ac|bd)`, by `Y^K_ad = B̃^K_ac t_ij^cd` and never the
/// four-index integral.
#[debug_requires(eq!([t.o, t.v], [d.o, d.v]), "the amplitudes are over the integrals' orbitals")]
#[must_use]
pub fn ladder_term(d: &Integrals, t: &Amplitudes) -> Vec<f64> {
    let (o, v, k) = (d.o, d.v, d.naux);
    let b = d.b_block(Block::Vir, Block::Vir);
    // [K, d, b] from [K, b, d].
    let swap = |x: &[f64]| -> Vec<f64> {
        let mut out = Vec::with_capacity(x.len());
        for row in 0..v {
            for column in 0..v {
                out.extend_from_slice(&x[k * (row + v * column)..][..k]);
            }
        }
        out
    };
    let b_swapped = swap(&b);
    let pairs: Vec<(usize, usize)> = (0..o).flat_map(|j| (0..=j).map(move |i| (i, j))).collect();
    let blocks: Vec<Vec<f64>> = pairs
        .par_iter()
        .map(|&(i, j)| {
            let y = matmul(&b, (k * v, v), false, t.pair(i, j), (v, v), false);
            let y = swap(&y);
            matmul(&y, (k * v, v), true, &b_swapped, (k * v, v), false)
        })
        .collect();
    let mut out = vec![0.0; t.t2.len()];
    for (&(i, j), block) in pairs.iter().zip(&blocks) {
        out[v * v * (j + o * i)..][..v * v].copy_from_slice(&transposed(block, (v, v)));
        out[v * v * (i + o * j)..][..v * v].copy_from_slice(block);
    }
    out
}

/// The term `ring` of the doubles residual at dressed integrals `d`: the
/// exchange-like and Coulomb-like particle–hole contractions.
#[debug_requires(eq!([t.o, t.v], [d.o, d.v]), "the amplitudes are over the integrals' orbitals")]
#[must_use]
pub fn ring_term(d: &Integrals, t: &Amplitudes) -> Vec<f64> {
    use Block::{Occ, Vir};
    let (o, v) = (d.o, d.v);
    let ov = o * v;
    let product = |a: &[f64], b: &[f64]| par_matmul(a, (ov, ov), false, b, (ov, ov));
    let k = exchange_matrix(d);
    let k_x = exchanged(&k, o, v);
    let t_mat = to_matrix(&t.t2, o, v);
    let t_x = exchanged(&t_mat, o, v);
    let u = combination(2.0, &t_mat, -1.0, &t_x);
    // (ki|ac) and (ai|kc), both as [(a, i), (c, k)].
    let oovv = d.four_index([Occ, Occ, Vir, Vir]);
    let voov = d.four_index([Vir, Occ, Occ, Vir]);
    let (mut g_x, mut g) = (vec![0.0; ov * ov], vec![0.0; ov * ov]);
    for m in 0..o {
        for c in 0..v {
            for i in 0..o {
                for a in 0..v {
                    let to = (a + v * i) + ov * (c + v * m);
                    g_x[to] = oovv[(m + o * i) + o * o * (a + v * c)];
                    g[to] = voov[(a + v * i) + ov * (m + o * c)];
                }
            }
        }
    }
    // C = (ki|ac) − ½ t_li^ad (kd|lc);  Z = C[(a, i), (c, k)] t_kj^bc.
    let c = combination(1.0, &g_x, -0.5, &product(&t_x, &k_x));
    let z = product(&c, &transposed(&t_x, (ov, ov)));
    // D = L̃_aikc + ½ u_il^ad L_ldkc.
    let l = combination(2.0, &k, -1.0, &k_x);
    let mut dd = combination(2.0, &g, -1.0, &g_x);
    dd.iter_mut()
        .zip(&product(&u, &l))
        .for_each(|(x, y)| *x += 0.5 * y);
    let du = product(&dd, &transposed(&u, (ov, ov)));
    let half = combination(-0.5, &z, -1.0, &exchanged(&z, o, v));
    plus_partner(&to_blocks(&combination(1.0, &half, 0.5, &du), o, v), o, v)
}

/// The singles residual at dressed integrals `d`, at `a + v i`: `F̃_ai` and
/// its three T2 contractions.
#[debug_requires(eq!([t.o, t.v], [d.o, d.v]), "the amplitudes are over the integrals' orbitals")]
#[must_use]
pub fn singles_residual(d: &Integrals, t: &Amplitudes) -> Vec<f64> {
    use Block::{Occ, Vir};
    let (o, v, k) = (d.o, d.v, d.naux);
    let ov = o * v;
    let t_mat = to_matrix(&t.t2, o, v);
    let u = combination(2.0, &t_mat, -1.0, &exchanged(&t_mat, o, v));
    let mut r = d.fock_block(Vir, Occ);
    // Σ_kc u_ik^ac F̃_kc.
    let f_vo = transposed(&d.fock_block(Occ, Vir), (o, v));
    let term = matmul(&u, (ov, ov), false, &f_vo, (ov, 1), false);
    r.iter_mut().zip(&term).for_each(|(x, y)| *x += y);
    // M^K_di = Σ_kc B^K_kc u_ki^cd.
    let b_ov = d.b_block(Occ, Vir);
    let mut b_vo = Vec::with_capacity(b_ov.len());
    for i in 0..o {
        for a in 0..v {
            b_vo.extend_from_slice(&b_ov[k * (i + o * a)..][..k]);
        }
    }
    let m = par_matmul(&b_vo, (k, ov), false, &u, (ov, ov));
    // Σ_kcd u_ki^cd (ad|kc) = Σ_Kd B̃^K_ad M^K_di.
    let b_vv = d.b_block(Vir, Vir);
    let b_oo = d.b_block(Occ, Occ);
    for i in 0..o {
        for e in 0..v {
            let column = &m[k * (e + v * i)..][..k];
            let term = matmul(
                &b_vv[k * v * e..][..k * v],
                (k, v),
                true,
                column,
                (k, 1),
                false,
            );
            r[v * i..][..v]
                .iter_mut()
                .zip(&term)
                .for_each(|(x, y)| *x += y);
        }
    }
    // −Σ_klc u_kl^ac (ki|lc) = −Σ_Kk M^K_ak B̃^K_ki, u_kl^ac = u_lk^ca.
    for i in 0..o {
        for j in 0..o {
            let column = &b_oo[k * (j + o * i)..][..k];
            let term = matmul(
                &m[k * v * j..][..k * v],
                (k, v),
                true,
                column,
                (k, 1),
                false,
            );
            r[v * i..][..v]
                .iter_mut()
                .zip(&term)
                .for_each(|(x, y)| *x -= y);
        }
    }
    r
}

/// Both residuals at **undressed** `integrals`: [`dress`], then the terms
/// summed.
#[must_use]
pub fn residuals(integrals: &Integrals, t: &Amplitudes) -> Amplitudes {
    let d = dress(integrals, &t.t1);
    let mut t2 = fock_term(&d, t);
    for term in [ladder_term(&d, t), ring_term(&d, t)] {
        t2.iter_mut().zip(&term).for_each(|(x, y)| *x += y);
    }
    Amplitudes {
        t1: singles_residual(&d, t),
        t2,
        ..*t
    }
}

/// The correlation energy `Σ (t_ij^ab + t_i^a t_j^b)(2 (ia|jb) − (ib|ja)) +
/// 2 Σ F_ia t_i^a`, hartree.
#[must_use]
pub fn energy(integrals: &Integrals, t: &Amplitudes) -> f64 {
    let (o, v) = (t.o, t.v);
    let k = to_blocks(&exchange_matrix(integrals), o, v);
    let mut energy = 0.0;
    for j in 0..o {
        for i in 0..o {
            let block = &k[v * v * (i + o * j)..][..v * v];
            let t_ij = t.pair(i, j);
            for b in 0..v {
                for a in 0..v {
                    energy += (t_ij[a + v * b] + t.t1[a + v * i] * t.t1[b + v * j])
                        * (2.0 * block[a + v * b] - block[b + v * a]);
                }
            }
        }
    }
    let f_vo = transposed(&integrals.fock_block(Block::Occ, Block::Vir), (o, v));
    energy + 2.0 * f_vo.iter().zip(&t.t1).map(|(f, t)| f * t).sum::<f64>()
}

/// [`solve`]'s answer.
#[derive(Clone, Debug)]
pub struct Solution {
    /// The converged amplitudes.
    pub amplitudes: Amplitudes,
    /// Their energy, hartree.
    pub energy: f64,
    /// The Jacobi updates made.
    pub iterations: usize,
    /// The residuals' norm there.
    pub residual: f64,
}

/// The CCSD amplitudes at undressed `integrals`: Jacobi updates over the
/// Fock diagonal from zero, extrapolated by DIIS over 8, until the norm of
/// both residuals together is at most `tolerance`.
///
/// # Errors
///
/// [`Error::max_iterations_exceeded`] after 100 updates.
pub fn solve(integrals: &Integrals, tolerance: f64) -> Result<Solution> {
    const MAX_ITERATIONS: usize = 100;
    const DIIS: usize = 8;
    let (o, v, n) = (integrals.o, integrals.v, integrals.n());
    let e = |p: usize| integrals.fock[p + n * p];
    let mut t = Amplitudes {
        o,
        v,
        t1: vec![0.0; o * v],
        t2: vec![0.0; o * o * v * v],
    };
    let mut history = Vec::new();
    for iterations in 0..=MAX_ITERATIONS {
        let r = residuals(integrals, &t);
        let norm = r.t1.iter().chain(&r.t2).map(|x| x * x).sum::<f64>().sqrt();
        if norm <= tolerance {
            return Ok(Solution {
                energy: energy(integrals, &t),
                amplitudes: t,
                iterations,
                residual: norm,
            });
        }
        let mut next = t.clone();
        for i in 0..o {
            for a in 0..v {
                next.t1[a + v * i] -= r.t1[a + v * i] / (e(o + a) - e(i));
            }
        }
        for j in 0..o {
            for i in 0..o {
                for b in 0..v {
                    for a in 0..v {
                        let at = a + v * (b + v * (i + o * j));
                        next.t2[at] -= r.t2[at] / (e(o + a) + e(o + b) - e(i) - e(j));
                    }
                }
            }
        }
        history.push((vec![next.t1, next.t2], vec![r.t1, r.t2]));
        if history.len() > DIIS {
            history.remove(0);
        }
        let mut blocks = extrapolate(&mut history).into_iter();
        t.t1 = blocks.next().unwrap_or_default();
        t.t2 = blocks.next().unwrap_or_default();
    }
    Err(Error::max_iterations_exceeded(format!(
        "the dense CCSD residual is above {tolerance:e} after {MAX_ITERATIONS} updates"
    )))
}
