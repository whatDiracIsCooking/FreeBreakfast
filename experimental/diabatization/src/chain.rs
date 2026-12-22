//! The Pariser-Parr-Pople chain by exact diagonalization, and its population
//! stacks (`note.md` §8).
//!
//! An open chain of `n` sites (`n` even, 2 to 8) at half filling and
//! `S_z = 0`, in the particle-hole-symmetric form
//!
//! `H = Σ_K ε_K n_K − Σ_{⟨KL⟩,σ} t_KL (c†_Kσ c_Lσ + h.c.)
//!      + U Σ_K (n_K↑ − ½)(n_K↓ − ½) + ½ Σ_{K≠L} γ_KL (n_K − 1)(n_L − 1)`,
//!
//! with bond `K`–`K+1`'s hopping `t(1 + δ)` for even `K` and `t(1 − δ)` for
//! odd `K`, and `γ` zero (the Hubbard chain) or Ohno's from the site
//! positions. The determinant basis is every pair of bit strings (α string,
//! β string) with `n/2` bits each; determinant `I = i_α · n_strings + i_β`,
//! its strings in increasing order. Bit `K` of a string is site `K`. A
//! determinant is `Π_{K∈α↑} c†_Kα Π_{K∈β↑} c†_Kβ |0⟩`, each product in
//! increasing `K`: every α operator to the left of every β one.
//!
//! The states are real vectors over the determinants. Every N×N matrix is a
//! row-major `[f64]`, entry `(r, c)` at `r·N + c`, as in [`crate::functional`].

use std::collections::BTreeMap;
use std::fmt;

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{self, ComputeEigenvectors};
use faer::{Mat, MatRef, Par};
use rayon::ThreadPool;
use rayon::prelude::*;

use crate::functional::Stack;

/// `e²/(4πε₀)` in eV·Å (CODATA 2018: 14.399 645 eV·Å), the Ohno form's
/// constant.
pub const COULOMB_EV_ANGSTROM: f64 = 14.399_645;

/// Why a chain, a fragment list or a diagonalization was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum ChainError {
    /// `n` is odd or outside 2 to 8: half filling at `S_z = 0` needs `n` even.
    Sites(usize),
    /// `ε` does not have one entry per site.
    SiteEnergies { len: usize, n: usize },
    /// The positions do not have one entry per site.
    Positions { len: usize, n: usize },
    /// Two sites sit at the same point, or a parameter is not finite.
    Parameter(&'static str),
    /// More states than determinants, or none.
    States { count: usize, dim: usize },
    /// A fragment is empty or names a site past the chain.
    Fragment(usize),
    /// faer's symmetric eigendecomposition failed.
    Eigen,
}

impl fmt::Display for ChainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ChainError::Sites(n) => write!(f, "{n} sites: need n even, 2 to 8"),
            ChainError::SiteEnergies { len, n } => {
                write!(f, "{len} site energies for {n} sites")
            }
            ChainError::Positions { len, n } => write!(f, "{len} positions for {n} sites"),
            ChainError::Parameter(what) => write!(f, "bad parameter: {what}"),
            ChainError::States { count, dim } => {
                write!(f, "{count} states asked of {dim} determinants")
            }
            ChainError::Fragment(i) => write!(f, "fragment {i} is empty or out of range"),
            ChainError::Eigen => write!(f, "the eigendecomposition did not converge"),
        }
    }
}

impl std::error::Error for ChainError {}

/// The inter-site repulsion `γ_KL`, `K ≠ L`.
#[derive(Clone, Debug, PartialEq)]
pub enum Coulomb {
    /// `γ = 0`: the Hubbard chain.
    Hubbard,
    /// Ohno: `γ_KL = U / √(1 + (U r_KL / e²)²)`, `e²` =
    /// [`COULOMB_EV_ANGSTROM`], so `U` and `t` are in eV and the positions in
    /// Å.
    Ohno { positions: Vec<[f64; 3]> },
}

/// The model's parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct Chain {
    /// The number of sites, even, 2 to 8.
    pub n: usize,
    /// The hopping `t`.
    pub t: f64,
    /// The alternation `δ`: bond `K`–`K+1` hops `t(1 + δ)` for even `K`,
    /// `t(1 − δ)` for odd `K`.
    pub delta: f64,
    /// The on-site repulsion `U`.
    pub u: f64,
    /// The site energies `ε_K`, one per site.
    pub eps: Vec<f64>,
    /// `γ_KL`.
    pub coulomb: Coulomb,
}

impl Chain {
    /// The Hubbard chain, `ε = 0`, `γ = 0`.
    pub fn hubbard(n: usize, t: f64, delta: f64, u: f64) -> Chain {
        Chain {
            n,
            t,
            delta,
            u,
            eps: vec![0.0; n],
            coulomb: Coulomb::Hubbard,
        }
    }

    /// The PPP chain with Ohno's `γ` at `positions` (Å), `ε = 0`.
    pub fn ohno(n: usize, t: f64, delta: f64, u: f64, positions: Vec<[f64; 3]>) -> Chain {
        Chain {
            n,
            t,
            delta,
            u,
            eps: vec![0.0; n],
            coulomb: Coulomb::Ohno { positions },
        }
    }

    /// Bond `K`–`K+1`'s hopping.
    pub fn hopping(&self, bond: usize) -> f64 {
        if bond.is_multiple_of(2) {
            self.t * (1.0 + self.delta)
        } else {
            self.t * (1.0 - self.delta)
        }
    }

    /// `γ`, n×n row-major, zero on the diagonal (the on-site term is `U`).
    pub fn gamma(&self) -> Vec<f64> {
        let n = self.n;
        let mut g = vec![0.0; n * n];
        if let Coulomb::Ohno { positions } = &self.coulomb {
            for k in 0..n {
                for l in 0..n {
                    if k != l {
                        let r = distance(&positions[k], &positions[l]);
                        g[k * n + l] =
                            self.u / (1.0 + (self.u * r / COULOMB_EV_ANGSTROM).powi(2)).sqrt();
                    }
                }
            }
        }
        g
    }

    fn check(&self) -> Result<(), ChainError> {
        let n = self.n;
        if !(2..=8).contains(&n) || !n.is_multiple_of(2) {
            return Err(ChainError::Sites(n));
        }
        if self.eps.len() != n {
            return Err(ChainError::SiteEnergies {
                len: self.eps.len(),
                n,
            });
        }
        let finite = [self.t, self.delta, self.u]
            .iter()
            .chain(&self.eps)
            .all(|x| x.is_finite());
        if !finite {
            return Err(ChainError::Parameter("t, δ, U and ε must be finite"));
        }
        if let Coulomb::Ohno { positions } = &self.coulomb {
            if positions.len() != n {
                return Err(ChainError::Positions {
                    len: positions.len(),
                    n,
                });
            }
            if !positions.iter().flatten().all(|x| x.is_finite()) {
                return Err(ChainError::Parameter("positions must be finite"));
            }
            for k in 0..n {
                for l in 0..k {
                    if distance(&positions[k], &positions[l]) == 0.0 {
                        return Err(ChainError::Parameter("two sites at one point"));
                    }
                }
            }
        }
        Ok(())
    }
}

fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// A planar all-trans polyene's sites (Å): a zig-zag in the xy plane with
/// 120° bond angles, bond `K`–`K+1` of length `r_even` for even `K` (the
/// short, double bonds when `δ > 0`) and `r_odd` for odd `K`, centred on the
/// origin. The chain's inversion `K → n − 1 − K` is the point inversion
/// through the origin for even `n`.
pub fn polyene_positions(n: usize, r_even: f64, r_odd: f64) -> Vec<[f64; 3]> {
    let half = std::f64::consts::FRAC_PI_6; // each bond ±30° off the x axis
    let mut p = vec![[0.0; 3]; n];
    for k in 1..n {
        let r = if (k - 1) % 2 == 0 { r_even } else { r_odd };
        let sign = if (k - 1) % 2 == 0 { 1.0 } else { -1.0 };
        p[k] = [
            p[k - 1][0] + r * half.cos(),
            p[k - 1][1] + sign * r * half.sin(),
            0.0,
        ];
    }
    let mut c = [0.0; 3];
    for q in &p {
        for d in 0..3 {
            c[d] += q[d] / n as f64;
        }
    }
    for q in &mut p {
        for d in 0..3 {
            q[d] -= c[d];
        }
    }
    p
}

/// The determinants: every (α string, β string) with `n/2` bits each.
#[derive(Clone, Debug)]
pub struct Basis {
    n: usize,
    strings: Vec<u32>,
    index: Vec<usize>,
}

impl Basis {
    fn new(n: usize) -> Basis {
        let strings: Vec<u32> = (0..1u32 << n)
            .filter(|s| s.count_ones() as usize == n / 2)
            .collect();
        let mut index = vec![usize::MAX; 1 << n];
        for (i, &s) in strings.iter().enumerate() {
            index[s as usize] = i;
        }
        Basis { n, strings, index }
    }

    /// The number of sites.
    pub fn sites(&self) -> usize {
        self.n
    }

    /// The number of strings of one spin, `C(n, n/2)`.
    pub fn strings(&self) -> usize {
        self.strings.len()
    }

    /// The number of determinants, `C(n, n/2)²` (4900 at `n` = 8).
    pub fn dim(&self) -> usize {
        self.strings.len() * self.strings.len()
    }

    /// Determinant `i`'s (α string, β string).
    pub fn determinant(&self, i: usize) -> (u32, u32) {
        let m = self.strings.len();
        (self.strings[i / m], self.strings[i % m])
    }

    /// The index of the determinant with these strings, if they have `n/2`
    /// bits each.
    pub fn index(&self, alpha: u32, beta: u32) -> Option<usize> {
        let a = *self.index.get(alpha as usize)?;
        let b = *self.index.get(beta as usize)?;
        (a != usize::MAX && b != usize::MAX).then(|| a * self.strings.len() + b)
    }

    /// Site `k`'s occupation `n_K` (0, 1 or 2) in determinant `i`.
    pub fn occupation(&self, i: usize, k: usize) -> u32 {
        let (a, b) = self.determinant(i);
        ((a >> k) & 1) + ((b >> k) & 1)
    }

    /// Whether every site of determinant `i` holds one electron (the
    /// covalent, neutral determinants).
    pub fn is_covalent(&self, i: usize) -> bool {
        let (a, b) = self.determinant(i);
        a ^ b == (1u32 << self.n) - 1
    }

    fn word(&self, i: usize) -> u64 {
        let (a, b) = self.determinant(i);
        a as u64 | ((b as u64) << self.n)
    }

    fn index_of_word(&self, w: u64) -> usize {
        let mask = (1u64 << self.n) - 1;
        self.index((w & mask) as u32, (w >> self.n) as u32)
            .expect("a word of the sector")
    }
}

/// `(−1)^(occupied spin orbitals below p)`, the sign of `c_p` or `c†_p` on
/// the word.
fn below(word: u64, p: usize) -> f64 {
    if (word & ((1u64 << p) - 1)).count_ones().is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

/// `c†_q c_p` on `word`: the new word and its sign, if both act.
fn excite(word: u64, q: usize, p: usize) -> Option<(u64, f64)> {
    if word & (1 << p) == 0 {
        return None;
    }
    let mid = word & !(1u64 << p);
    if mid & (1 << q) != 0 {
        return None;
    }
    Some((mid | (1 << q), below(word, p) * below(mid, q)))
}

/// The model: the chain, its determinant basis, and its symmetries.
#[derive(Clone, Debug)]
pub struct Model {
    chain: Chain,
    basis: Basis,
    gamma: Vec<f64>,
    diagonal: Vec<f64>,
    /// `J`'s image of each determinant and its sign.
    ph: Vec<(usize, f64)>,
    /// The inversion's image of each determinant (its sign is +1).
    inversion: Vec<usize>,
}

impl Model {
    /// The model of `chain`, refused if `n` is not even in 2 to 8, `ε` or
    /// the positions have the wrong length, or a parameter is not finite.
    pub fn new(chain: Chain) -> Result<Model, ChainError> {
        chain.check()?;
        let n = chain.n;
        let basis = Basis::new(n);
        let gamma = chain.gamma();
        let diagonal = (0..basis.dim())
            .map(|i| {
                let occ: Vec<f64> = (0..n).map(|k| basis.occupation(i, k) as f64).collect();
                let (a, b) = basis.determinant(i);
                let mut e = 0.0;
                for k in 0..n {
                    let up = ((a >> k) & 1) as f64 - 0.5;
                    let down = ((b >> k) & 1) as f64 - 0.5;
                    e += chain.eps[k] * occ[k] + chain.u * up * down;
                    for l in 0..n {
                        if l != k {
                            e += 0.5 * gamma[k * n + l] * (occ[k] - 1.0) * (occ[l] - 1.0);
                        }
                    }
                }
                e
            })
            .collect();
        let mut model = Model {
            chain,
            basis,
            gamma,
            diagonal,
            ph: Vec::new(),
            inversion: Vec::new(),
        };
        model.inversion = (0..model.basis.dim())
            .map(|i| {
                let (a, b) = model.basis.determinant(i);
                model
                    .basis
                    .index(reverse(a, n), reverse(b, n))
                    .expect("in the sector")
            })
            .collect();
        model.ph = (0..model.basis.dim()).map(|i| model.ph_raw(i)).collect();
        // The phase of J: the M = 0 member of the highest spin multiplet, a
        // covalent state with S = n/2, has J = (−1)^(n/2), so that J·(−1)^S
        // is +1 on the covalent determinants' span (note.md §8).
        let f = model.ferromagnet();
        let jf = model.apply_ph(&f);
        let j: f64 = f.iter().zip(&jf).map(|(x, y)| x * y).sum();
        let want = if (n / 2).is_multiple_of(2) { 1.0 } else { -1.0 };
        if j * want < 0.0 {
            for e in &mut model.ph {
                e.1 = -e.1;
            }
        }
        Ok(model)
    }

    /// The chain.
    pub fn chain(&self) -> &Chain {
        &self.chain
    }

    /// The determinant basis.
    pub fn basis(&self) -> &Basis {
        &self.basis
    }

    /// `γ_KL`, n×n row-major.
    pub fn gamma(&self) -> &[f64] {
        &self.gamma
    }

    /// The number of determinants.
    pub fn dim(&self) -> usize {
        self.basis.dim()
    }

    /// Row `i` of `H`: the diagonal, then `(j, H_ij)` for each determinant a
    /// hop away.
    fn row(&self, i: usize) -> (f64, Vec<(usize, f64)>) {
        let n = self.chain.n;
        let w = self.basis.word(i);
        let mut off = Vec::new();
        for spin in 0..2 {
            let shift = spin * n;
            for bond in 0..n - 1 {
                let t = self.chain.hopping(bond);
                for (p, q) in [(bond, bond + 1), (bond + 1, bond)] {
                    if let Some((v, sign)) = excite(w, q + shift, p + shift) {
                        off.push((self.basis.index_of_word(v), -t * sign));
                    }
                }
            }
        }
        (self.diagonal[i], off)
    }

    /// `H v`, one determinant's row at a time on `pool`, collected by index.
    ///
    /// # Panics
    ///
    /// If `v` is not [`Model::dim`] long.
    pub fn apply(&self, pool: &ThreadPool, v: &[f64]) -> Vec<f64> {
        assert_eq!(v.len(), self.dim(), "one amplitude per determinant");
        pool.install(|| {
            (0..self.dim())
                .into_par_iter()
                .map(|i| {
                    let (d, off) = self.row(i);
                    off.iter().fold(d * v[i], |s, &(j, h)| s + h * v[j])
                })
                .collect()
        })
    }

    /// The dense `H`, dim×dim row-major, from the same rows as
    /// [`Model::apply`], on `pool`.
    pub fn dense(&self, pool: &ThreadPool) -> Vec<f64> {
        let dim = self.dim();
        let mut h = vec![0.0; dim * dim];
        pool.install(|| {
            h.par_chunks_mut(dim).enumerate().for_each(|(i, out)| {
                let (d, off) = self.row(i);
                out[i] = d;
                for (j, x) in off {
                    out[j] += x;
                }
            })
        });
        h
    }

    /// The lowest `count` eigenstates, from faer's symmetric
    /// eigendecomposition of [`Model::dense`]. Within a degenerate level
    /// (energies within `1e-9 (1 + max |E|)`) the states are turned to
    /// eigenstates of `S²` and of the symmetries the model has (`J` at
    /// `ε = 0`, the inversion when `ε` and `γ` are inversion-symmetric), so
    /// each comes out with definite labels; a level cut by `count` is
    /// resolved whole first.
    pub fn lowest(&self, pool: &ThreadPool, count: usize) -> Result<States, ChainError> {
        let dim = self.dim();
        if count == 0 || count > dim {
            return Err(ChainError::States { count, dim });
        }
        let h = self.dense(pool);
        let m = Mat::<f64>::from_fn(dim, dim, |r, c| h[r * dim + c]);
        drop(h);
        let (energies, u) = eigen(m.as_ref())?;
        let scale = 1.0 + energies.iter().fold(0.0_f64, |a, e| a.max(e.abs()));
        // The levels the first `count` states touch, whole.
        let mut end = count;
        while end < dim && energies[end] - energies[end - 1] < 1e-9 * scale {
            end += 1;
        }
        let mut vectors: Vec<Vec<f64>> = (0..end)
            .map(|a| (0..dim).map(|i| u[(i, a)]).collect())
            .collect();
        let has_ph = self.has_particle_hole();
        let has_inv = self.has_inversion();
        let mut start = 0;
        while start < end {
            let mut stop = start + 1;
            while stop < end && energies[stop] - energies[stop - 1] < 1e-9 * scale {
                stop += 1;
            }
            if stop - start > 1 {
                self.adapt(&mut vectors[start..stop], has_ph, has_inv)?;
            }
            start = stop;
        }
        vectors.truncate(count);
        let labels = vectors.iter().map(|v| self.labels(v)).collect();
        Ok(States {
            energies: energies[..count].to_vec(),
            vectors,
            labels,
        })
    }

    /// Turns a degenerate level's states to eigenstates of
    /// `S² + J/4 + I/16` (the terms the model has), whose eigenvalues tell
    /// every label triple apart.
    fn adapt(&self, level: &mut [Vec<f64>], ph: bool, inv: bool) -> Result<(), ChainError> {
        let m = level.len();
        let sp: Vec<Vec<f64>> = level.iter().map(|v| self.raise(v)).collect();
        let jv: Vec<Vec<f64>> = level.iter().map(|v| self.apply_ph(v)).collect();
        let iv: Vec<Vec<f64>> = level.iter().map(|v| self.apply_inversion(v)).collect();
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
        let mut op = Mat::<f64>::zeros(m, m);
        for a in 0..m {
            for b in 0..m {
                let mut x = dot(&sp[a], &sp[b]);
                if ph {
                    x += 0.25 * 0.5 * (dot(&level[a], &jv[b]) + dot(&level[b], &jv[a]));
                }
                if inv {
                    x += 0.0625 * 0.5 * (dot(&level[a], &iv[b]) + dot(&level[b], &iv[a]));
                }
                op[(a, b)] = x;
            }
        }
        let (_, r) = eigen(op.as_ref())?;
        let old = level.to_vec();
        for (b, out) in level.iter_mut().enumerate() {
            for (i, x) in out.iter_mut().enumerate() {
                *x = (0..m).map(|a| old[a][i] * r[(a, b)]).sum();
            }
        }
        Ok(())
    }

    /// Whether `J` commutes with `H`: every `ε_K` zero.
    pub fn has_particle_hole(&self) -> bool {
        self.chain.eps.iter().all(|&e| e == 0.0)
    }

    /// Whether the inversion `K → n − 1 − K` commutes with `H`: `ε` and `γ`
    /// symmetric under it (to 1e-12 relative to `γ`'s largest entry).
    pub fn has_inversion(&self) -> bool {
        let n = self.chain.n;
        let eps = (0..n).all(|k| self.chain.eps[k] == self.chain.eps[n - 1 - k]);
        let scale = self.gamma.iter().fold(0.0_f64, |a, g| a.max(g.abs()));
        let gamma = (0..n).all(|k| {
            (0..n).all(|l| {
                (self.gamma[k * n + l] - self.gamma[(n - 1 - k) * n + (n - 1 - l)]).abs()
                    <= 1e-12 * scale
            })
        });
        eps && gamma
    }

    /// `J` on determinant `i` before its phase is fixed: `J c_Kσ J⁻¹ =
    /// (−1)^K c†_Kσ`, `J|0⟩` = the full determinant.
    fn ph_raw(&self, i: usize) -> (usize, f64) {
        let n = self.chain.n;
        let w = self.basis.word(i);
        // J|D⟩ = Π_{p ∈ D, increasing} (−1)^{site p} c_p |full⟩: apply the
        // rightmost (largest p) first.
        let mut v: u64 = (1u64 << (2 * n)) - 1;
        let mut sign = 1.0;
        for p in (0..2 * n).rev() {
            if w & (1 << p) != 0 {
                let site = p % n;
                if site % 2 == 1 {
                    sign = -sign;
                }
                sign *= below(v, p);
                v &= !(1u64 << p);
            }
        }
        (self.basis.index_of_word(v), sign)
    }

    /// `J v`, the particle-hole transformation.
    pub fn apply_ph(&self, v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; v.len()];
        for (i, &(j, s)) in self.ph.iter().enumerate() {
            out[j] += s * v[i];
        }
        out
    }

    /// The inversion `K → n − 1 − K` on `v`.
    pub fn apply_inversion(&self, v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; v.len()];
        for (i, &j) in self.inversion.iter().enumerate() {
            out[j] += v[i];
        }
        out
    }

    /// `S₊ v = Σ_K c†_Kα c_Kβ v`, as a map from (α, β) words of the
    /// `S_z = 1` sector to amplitudes.
    fn raise_map(&self, v: &[f64]) -> BTreeMap<u64, f64> {
        let n = self.chain.n;
        let mut out = BTreeMap::new();
        for (i, &x) in v.iter().enumerate() {
            if x == 0.0 {
                continue;
            }
            let w = self.basis.word(i);
            for k in 0..n {
                if let Some((u, s)) = excite(w, k, k + n) {
                    *out.entry(u).or_insert(0.0) += s * x;
                }
            }
        }
        out
    }

    /// `S₊ v` as a vector over the `S_z = 1` words in increasing order (a
    /// basis shared by every `v`: all of them).
    fn raise(&self, v: &[f64]) -> Vec<f64> {
        let n = self.chain.n;
        // S_z = 1: n/2 + 1 α bits, n/2 − 1 β bits; enumerate densely.
        let alpha: Vec<u32> = (0..1u32 << n)
            .filter(|s| s.count_ones() as usize == n / 2 + 1)
            .collect();
        let beta: Vec<u32> = (0..1u32 << n)
            .filter(|s| s.count_ones() as usize == n / 2 - 1)
            .collect();
        let mut pos = BTreeMap::new();
        for &a in &alpha {
            for &b in &beta {
                let w = a as u64 | ((b as u64) << n);
                let len = pos.len();
                pos.insert(w, len);
            }
        }
        let mut out = vec![0.0; pos.len()];
        for (w, x) in self.raise_map(v) {
            out[pos[&w]] += x;
        }
        out
    }

    /// `⟨v|S²|v⟩ = ‖S₊ v‖²` (at `S_z = 0`, `S² = S₋S₊`).
    pub fn spin_squared(&self, v: &[f64]) -> f64 {
        self.raise_map(v).values().map(|x| x * x).sum()
    }

    /// The `M = 0` member of the `S = n/2` multiplet, `(S₋)^(n/2)` on the
    /// all-α determinant, normalized.
    fn ferromagnet(&self) -> Vec<f64> {
        let n = self.chain.n;
        let mut cur: BTreeMap<u64, f64> = BTreeMap::new();
        cur.insert((1u64 << n) - 1, 1.0);
        for _ in 0..n / 2 {
            let mut next = BTreeMap::new();
            for (&w, &x) in &cur {
                for k in 0..n {
                    if let Some((u, s)) = excite(w, k + n, k) {
                        *next.entry(u).or_insert(0.0) += s * x;
                    }
                }
            }
            cur = next;
        }
        let mut v = vec![0.0; self.dim()];
        for (w, x) in cur {
            v[self.basis.index_of_word(w)] = x;
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.iter().map(|x| x / norm).collect()
    }

    /// `v`'s labels: `⟨S²⟩` and `S`, and the parities the model has.
    pub fn labels(&self, v: &[f64]) -> Labels {
        let s2 = self.spin_squared(v);
        let spin = ((-1.0 + (1.0 + 4.0 * s2).sqrt()) / 2.0).round() as u32;
        let parity = |w: Vec<f64>| -> Option<i8> {
            let x: f64 = v.iter().zip(&w).map(|(a, b)| a * b).sum();
            if (x - 1.0).abs() < 1e-8 {
                Some(1)
            } else if (x + 1.0).abs() < 1e-8 {
                Some(-1)
            } else {
                None
            }
        };
        let particle_hole = if self.has_particle_hole() {
            parity(self.apply_ph(v))
        } else {
            None
        };
        let inversion = if self.has_inversion() {
            parity(self.apply_inversion(v))
        } else {
            None
        };
        let spin_is_exact = (s2 - (spin * (spin + 1)) as f64).abs() < 1e-8;
        let character = match (particle_hole, spin_is_exact) {
            (Some(j), true) => Some(
                if (j as i32) * if spin.is_multiple_of(2) { 1 } else { -1 } > 0 {
                    Character::Covalent
                } else {
                    Character::Ionic
                },
            ),
            _ => None,
        };
        Labels {
            spin_squared: s2,
            spin,
            inversion,
            particle_hole,
            character,
        }
    }

    /// The site-population matrices `⟨A| N_K |B⟩`, one per site, as a stack
    /// with unit weights.
    pub fn site_populations(&self, states: &States) -> Stack {
        let fragments: Vec<Vec<usize>> = (0..self.chain.n).map(|k| vec![k]).collect();
        self.fragment_populations(states, &fragments)
            .expect("each site is a fragment")
    }

    /// The fragment-population matrices `⟨A| Σ_{K∈F} N_K |B⟩`, one per
    /// fragment `F`, as a stack with unit weights.
    pub fn fragment_populations(
        &self,
        states: &States,
        fragments: &[Vec<usize>],
    ) -> Result<Stack, ChainError> {
        let n = self.chain.n;
        for (f, sites) in fragments.iter().enumerate() {
            if sites.is_empty() || sites.iter().any(|&k| k >= n) {
                return Err(ChainError::Fragment(f));
            }
        }
        let count = states.vectors.len();
        let matrices = fragments
            .iter()
            .map(|sites| {
                let occ: Vec<f64> = (0..self.dim())
                    .map(|i| {
                        sites
                            .iter()
                            .map(|&k| self.basis.occupation(i, k) as f64)
                            .sum()
                    })
                    .collect();
                let mut m = vec![0.0; count * count];
                for a in 0..count {
                    for b in 0..=a {
                        let x: f64 = (0..self.dim())
                            .map(|i| states.vectors[a][i] * occ[i] * states.vectors[b][i])
                            .sum();
                        m[a * count + b] = x;
                        m[b * count + a] = x;
                    }
                }
                m
            })
            .collect();
        Ok(Stack::new(count, matrices, vec![1.0; fragments.len()])
            .expect("symmetric by construction, unit weights"))
    }
}

/// faer's symmetric eigendecomposition of `a` (its lower triangle), on one
/// thread (`Par::Seq`): eigenvalues increasing, eigenvectors as columns.
fn eigen(a: MatRef<'_, f64>) -> Result<(Vec<f64>, Mat<f64>), ChainError> {
    let n = a.nrows();
    let mut s = Diag::<f64>::zeros(n);
    let mut u = Mat::<f64>::zeros(n, n);
    let par = Par::Seq;
    let mut buffer = MemBuffer::new(evd::self_adjoint_evd_scratch::<f64>(
        n,
        ComputeEigenvectors::Yes,
        par,
        Default::default(),
    ));
    evd::self_adjoint_evd(
        a,
        s.as_mut(),
        Some(u.as_mut()),
        par,
        MemStack::new(&mut buffer),
        Default::default(),
    )
    .map_err(|_| ChainError::Eigen)?;
    let col = s.column_vector();
    Ok(((0..n).map(|i| col[i]).collect(), u))
}

fn reverse(s: u32, n: usize) -> u32 {
    s.reverse_bits() >> (32 - n)
}

/// A state's character: covalent (`+`) if `J·(−1)^S = +1`, ionic (`−`) if
/// `−1` (`note.md` §8). Every covalent determinant's span is `+`, so a `−`
/// state has no covalent component; a `+` state may still carry ionic
/// determinants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Character {
    Covalent,
    Ionic,
}

/// One state's labels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Labels {
    /// `⟨S²⟩`.
    pub spin_squared: f64,
    /// `S`, from `⟨S²⟩ = S(S + 1)`, rounded.
    pub spin: u32,
    /// The parity under `K → n − 1 − K`, when the model has that symmetry
    /// and the state is an eigenstate of it (to 1e-8).
    pub inversion: Option<i8>,
    /// The parity under `J`, at `ε = 0`, likewise.
    pub particle_hole: Option<i8>,
    /// `J·(−1)^S`, when both are definite.
    pub character: Option<Character>,
}

/// Eigenstates: energies in increasing order, the vectors over the
/// determinants (one `Vec` per state, unit norm), and their labels.
#[derive(Clone, Debug)]
pub struct States {
    pub energies: Vec<f64>,
    pub vectors: Vec<Vec<f64>>,
    pub labels: Vec<Labels>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn pool(threads: usize) -> ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    }

    /// A seeded chain: `t` in [0.8, 1.2], `δ` in [0, 0.3], `U` in [1, 4],
    /// Ohno's `γ` on a polyene at half the chance (with `U` and `t` read in
    /// eV), and `ε` in ±0.3 when asked.
    fn random_chain(rng: &mut ChaCha8Rng, n: usize, eps: bool) -> Chain {
        let t = rng.random_range(0.8..1.2);
        let delta = rng.random_range(0.0..0.3);
        let u = rng.random_range(1.0..4.0);
        let mut chain = if rng.random_range(0.0..1.0) < 0.5 {
            Chain::hubbard(n, t, delta, u)
        } else {
            Chain::ohno(n, t, delta, u, polyene_positions(n, 1.35, 1.46))
        };
        if eps {
            chain.eps = (0..n).map(|_| rng.random_range(-0.3..0.3)).collect();
        }
        chain
    }

    /// The two-site model against the closed form of note.md §8, with and
    /// without a `γ`: singlets `−V/2 ± √(((U − V)/2)² + 4t'²)` and
    /// `U/2 − V`, the triplet `−U/2`.
    #[test]
    fn dimer_closed_form() {
        let p = pool(1);
        for (t, delta, u, ohno) in [
            (1.3, 0.2, 3.7, false),
            (1.0, 0.0, 0.0, false),
            (0.7, -0.4, 9.0, false),
            (2.4, 0.07, 11.13, true),
        ] {
            let chain = if ohno {
                Chain::ohno(2, t, delta, u, polyene_positions(2, 1.35, 1.46))
            } else {
                Chain::hubbard(2, t, delta, u)
            };
            let model = Model::new(chain).unwrap();
            let v = model.gamma()[1];
            let tp: f64 = t * (1.0 + delta);
            let root = (((u - v) / 2.0).powi(2) + 4.0 * tp * tp).sqrt();
            let mut want = [-v / 2.0 - root, -u / 2.0, u / 2.0 - v, -v / 2.0 + root];
            want.sort_by(f64::total_cmp);
            let states = model.lowest(&p, 4).unwrap();
            for (e, w) in states.energies.iter().zip(want) {
                assert!((e - w).abs() < 1e-12, "{e} against {w}");
            }
            if u > 0.0 {
                let l = &states.labels;
                assert_eq!(l[0].spin, 0);
                assert_eq!(l[0].character, Some(Character::Covalent));
                assert_eq!(l[0].inversion, Some(1));
                assert_eq!(l[1].spin, 1);
                assert_eq!(l[1].character, Some(Character::Covalent));
                // U/2 − V, the ungerade ionic singlet.
                assert_eq!(l[2].spin, 0);
                assert_eq!(l[2].character, Some(Character::Ionic));
                assert_eq!(l[2].inversion, Some(-1));
                // The gerade ionic singlet shares the ground state's labels.
                assert_eq!(l[3].character, Some(Character::Covalent));
            }
        }
    }

    /// `apply` is the dense matrix times the vector within 1e-13, and is
    /// identical on a 1-thread and a 4-thread pool; so is `dense`.
    #[test]
    fn apply_matches_dense_and_thread_count() {
        let mut rng = ChaCha8Rng::seed_from_u64(4998);
        let (one, four) = (pool(1), pool(4));
        for n in [2, 4, 6] {
            for _ in 0..3 {
                let model = Model::new(random_chain(&mut rng, n, true)).unwrap();
                let dim = model.dim();
                let h = model.dense(&one);
                assert_eq!(h, model.dense(&four));
                for r in 0..dim {
                    for c in 0..r {
                        assert_eq!(h[r * dim + c], h[c * dim + r]);
                    }
                }
                let v: Vec<f64> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
                let hv = model.apply(&one, &v);
                assert_eq!(hv, model.apply(&four, &v));
                for r in 0..dim {
                    let x: f64 = (0..dim).map(|c| h[r * dim + c] * v[c]).sum();
                    assert!((x - hv[r]).abs() < 1e-13, "{x} against {}", hv[r]);
                }
            }
        }
    }

    /// Hellmann-Feynman: `⟨A|N_K|A⟩ = ∂E_A/∂ε_K`, against a central
    /// difference at h = 1e-4 within 1e-8, on the states at least 0.05 from
    /// their neighbours.
    #[test]
    fn populations_are_energy_derivatives() {
        let mut rng = ChaCha8Rng::seed_from_u64(49981);
        let p = pool(4);
        let h = 1e-4;
        let mut checked = 0;
        for n in [4, 4, 6] {
            let chain = random_chain(&mut rng, n, true);
            let model = Model::new(chain.clone()).unwrap();
            let count = 6;
            let states = model.lowest(&p, count + 1).unwrap();
            let stack = model.site_populations(&states);
            let e = &states.energies;
            for k in 0..n {
                let shifted = |s: f64| {
                    let mut c = chain.clone();
                    c.eps[k] += s;
                    Model::new(c).unwrap().lowest(&p, count).unwrap().energies
                };
                let (plus, minus) = (shifted(h), shifted(-h));
                for a in 0..count {
                    let gap_below = if a == 0 {
                        f64::INFINITY
                    } else {
                        e[a] - e[a - 1]
                    };
                    if gap_below.min(e[a + 1] - e[a]) < 0.05 {
                        continue;
                    }
                    let fd = (plus[a] - minus[a]) / (2.0 * h);
                    let hf = stack.matrices()[k][a * (count + 1) + a];
                    assert!(
                        (fd - hf).abs() < 1e-8,
                        "n {n} K {k} A {a}: {fd} against {hf}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 30, "only {checked} cases");
    }

    /// At `ε = 0` every eigenstate's site populations are 1 within 1e-10,
    /// and its labels are definite.
    #[test]
    fn half_filling_populations_are_one() {
        let mut rng = ChaCha8Rng::seed_from_u64(49982);
        let p = pool(4);
        for n in [4, 6] {
            for _ in 0..2 {
                let model = Model::new(random_chain(&mut rng, n, false)).unwrap();
                let states = model.lowest(&p, model.dim()).unwrap();
                let stack = model.site_populations(&states);
                let count = model.dim();
                for m in stack.matrices() {
                    for a in 0..count {
                        assert!((m[a * count + a] - 1.0).abs() < 1e-10);
                    }
                }
                for l in &states.labels {
                    assert!(l.particle_hole.is_some() && l.inversion.is_some());
                    assert!(l.character.is_some());
                }
            }
        }
    }

    /// The labels name the character: the ground state is a covalent
    /// singlet, every ionic (`−`) state has no weight on the covalent
    /// determinants, and at large `U` the lowest `C(n, n/2)` states (the
    /// spin manifold) are all covalent.
    #[test]
    fn labels_name_covalent_and_ionic() {
        let p = pool(4);
        let mut rng = ChaCha8Rng::seed_from_u64(49983);
        for n in [2, 4, 6] {
            let model = Model::new(random_chain(&mut rng, n, false)).unwrap();
            let states = model.lowest(&p, model.dim()).unwrap();
            assert_eq!(states.labels[0].spin, 0);
            assert_eq!(states.labels[0].character, Some(Character::Covalent));
            let mut ionic = 0;
            for (v, l) in states.vectors.iter().zip(&states.labels) {
                if l.character == Some(Character::Ionic) {
                    ionic += 1;
                    let w: f64 = (0..model.dim())
                        .filter(|&i| model.basis().is_covalent(i))
                        .map(|i| v[i] * v[i])
                        .sum();
                    assert!(w < 1e-20, "covalent weight {w}");
                }
            }
            assert!(ionic > 0);
            let model = Model::new(Chain::hubbard(n, 1.0, 0.1, 200.0)).unwrap();
            let covalent = model.basis().strings();
            let states = model.lowest(&p, covalent + 1).unwrap();
            for l in &states.labels[..covalent] {
                assert_eq!(l.character, Some(Character::Covalent));
            }
            assert!(states.energies[covalent] - states.energies[covalent - 1] > 50.0);
        }
    }

    /// A fragment's population is the sum of its sites'; a stack the
    /// functional takes.
    #[test]
    fn fragment_populations_sum_sites() {
        let mut rng = ChaCha8Rng::seed_from_u64(49984);
        let model = Model::new(random_chain(&mut rng, 6, true)).unwrap();
        let states = model.lowest(&pool(2), 5).unwrap();
        let sites = model.site_populations(&states);
        let fragments = vec![vec![0, 1, 2], vec![3, 4, 5], vec![2]];
        let frag = model.fragment_populations(&states, &fragments).unwrap();
        assert_eq!(frag.n(), 5);
        for (f, sites_of) in fragments.iter().enumerate() {
            for e in 0..25 {
                let sum: f64 = sites_of.iter().map(|&k| sites.matrices()[k][e]).sum();
                assert!((frag.matrices()[f][e] - sum).abs() < 1e-14);
            }
        }
        // Σ_K N_K is the electron count: n on the diagonal, 0 off it.
        let all = model
            .fragment_populations(&states, &[vec![0, 1, 2, 3, 4, 5]])
            .unwrap();
        for a in 0..5 {
            for b in 0..5 {
                let want = if a == b { 6.0 } else { 0.0 };
                assert!((all.matrices()[0][a * 5 + b] - want).abs() < 1e-12);
            }
        }
        assert!(frag.maximize(None, Default::default()).is_ok());
    }

    #[test]
    fn refusals() {
        for n in [0, 1, 3, 10] {
            assert_eq!(
                Model::new(Chain::hubbard(n, 1.0, 0.0, 1.0)).unwrap_err(),
                ChainError::Sites(n)
            );
        }
        let mut c = Chain::hubbard(4, 1.0, 0.0, 1.0);
        c.eps.pop();
        assert!(matches!(
            Model::new(c),
            Err(ChainError::SiteEnergies { len: 3, n: 4 })
        ));
        let c = Chain::ohno(4, 1.0, 0.0, 1.0, vec![[0.0; 3]; 4]);
        assert!(matches!(Model::new(c), Err(ChainError::Parameter(_))));
        let model = Model::new(Chain::hubbard(2, 1.0, 0.0, 1.0)).unwrap();
        assert!(matches!(
            model.lowest(&pool(1), 5),
            Err(ChainError::States { count: 5, dim: 4 })
        ));
        let states = model.lowest(&pool(1), 2).unwrap();
        assert_eq!(
            model.fragment_populations(&states, &[vec![2]]).unwrap_err(),
            ChainError::Fragment(0)
        );
    }

    /// The n = 8 chain (4900 determinants) end to end: run by hand in
    /// release, `cargo test --release -- --ignored`.
    #[test]
    #[ignore = "n = 8: a 4900² dense eigendecomposition, release only"]
    fn octatetraene() {
        let p = pool(4);
        let model = Model::new(Chain::ohno(
            8,
            2.4,
            0.07,
            11.13,
            polyene_positions(8, 1.35, 1.46),
        ))
        .unwrap();
        assert_eq!(model.dim(), 4900);
        let states = model.lowest(&p, 8).unwrap();
        let stack = model.site_populations(&states);
        for m in stack.matrices() {
            for a in 0..8 {
                assert!((m[a * 8 + a] - 1.0).abs() < 1e-10);
            }
        }
        assert_eq!(states.labels[0].character, Some(Character::Covalent));
        for (e, l) in states.energies.iter().zip(&states.labels) {
            println!(
                "{e:12.6} S={} inv={:?} {:?}",
                l.spin, l.inversion, l.character
            );
        }
    }
}
