//! The dressed blocks and F̃ at the converged amplitudes, in fp64 on the
//! host (`docs/ccsd.md`, "The dressing", "The dressed Fock matrix").

use fb_core::primitives::lower_index;
use rayon::prelude::*;

use crate::levers::Input;

/// The blocks over the active orbitals, in `sigma::Fixed`'s layouts, and
/// F̃'s without Φ.
pub struct Dressed {
    pub vv: Vec<f64>,
    pub vv_t: Vec<f64>,
    pub ov: Vec<f64>,
    pub ov_t: Vec<f64>,
    pub oo: Vec<f64>,
    pub vo: Vec<f64>,
    pub f_ov: Vec<f64>,
    pub f_vv: Vec<f64>,
    pub f_oo: Vec<f64>,
}

/// B_Q,ps over every orbital, at `[Q, s, p]`.
struct Whole {
    q: usize,
    n: usize,
    b: Vec<f64>,
}

impl Whole {
    fn row(&self, p: usize, s: usize) -> &[f64] {
        &self.b[(p * self.n + s) * self.q..][..self.q]
    }

    /// `Σ_Q (2 J_Q B_Q,ps − Σ_o′ B_Q,po′ B_Q,o′s)`, `n × n` row-major.
    fn coulomb_exchange(&self, n_occ: usize) -> Vec<f64> {
        let mut j = vec![0.0; self.q];
        for i in 0..n_occ {
            j.iter_mut().zip(self.row(i, i)).for_each(|(j, b)| *j += b);
        }
        (0..self.n * self.n)
            .into_par_iter()
            .map(|at| {
                let (p, s) = (at / self.n, at % self.n);
                let k: f64 = (0..n_occ)
                    .map(|i| dot(self.row(p, i), self.row(i, s)))
                    .sum();
                2.0 * dot(&j, self.row(p, s)) - k
            })
            .collect()
    }

    /// Columns `s` of `ss` beside rows `p` of `ps`, `[Q, fast, slow]`, the
    /// slow index p, or s where `turned`.
    fn block(&self, (p0, np): (usize, usize), (s0, ns): (usize, usize), turned: bool) -> Vec<f64> {
        let (slow, fast) = if turned { (ns, np) } else { (np, ns) };
        let mut out = vec![0.0; slow * fast * self.q];
        out.par_chunks_mut(self.q).enumerate().for_each(|(at, x)| {
            let (y, z) = (at / fast, at % fast);
            let (p, s) = if turned { (z, y) } else { (y, z) };
            x.copy_from_slice(self.row(p0 + p, s0 + s));
        });
        out
    }
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

impl Dressed {
    pub fn new(of: &Input) -> Dressed {
        let (q, f, o, v) = (of.cut.q, of.cut.f, of.cut.o, of.cut.v);
        let (n_occ, n) = (f + o, f + o + v);
        let [oo, vo, vv] = &of.store;
        let (n_oo, n_vo, n_vv) = (oo.len() / q, vo.len() / q, vv.len() / q);
        let at = |x: usize, y: usize| lower_index(x.max(y), x.min(y));
        let mut b = vec![0.0; n * n * q];
        b.par_chunks_mut(q).enumerate().for_each(|(ps, row)| {
            let (hi, lo) = ((ps / n).max(ps % n), (ps / n).min(ps % n));
            for (r, x) in row.iter_mut().enumerate() {
                *x = match (hi < n_occ, lo < n_occ) {
                    (true, _) => oo[r * n_oo + at(hi, lo)],
                    (_, true) => vo[r * n_vo + hi - n_occ + v * lo],
                    _ => vv[r * n_vv + at(hi - n_occ, lo - n_occ)],
                };
            }
        });
        let mut whole = Whole { q, n, b };
        let bare = whole.coulomb_exchange(n_occ);
        // B (1 + t): column i of each row p.
        whole.b.par_chunks_mut(n * q).for_each(|row| {
            let (occ, vir) = row.split_at_mut(n_occ * q);
            for i in 0..o {
                let to = &mut occ[(f + i) * q..][..q];
                for (a, from) in vir.chunks(q).enumerate() {
                    let t = of.t1[i * v + a];
                    to.iter_mut().zip(from).for_each(|(x, y)| *x += t * y);
                }
            }
        });
        // (1 − t) of it: row a of each.
        {
            let (occ, vir) = whole.b.split_at_mut(n_occ * n * q);
            vir.par_chunks_mut(n * q).enumerate().for_each(|(a, to)| {
                for k in 0..o {
                    let t = of.t1[k * v + a];
                    let from = &occ[(f + k) * n * q..][..n * q];
                    to.iter_mut().zip(from).for_each(|(x, y)| *x -= t * y);
                }
            });
        }
        // F̃ = (1 − t) (ε − G) (1 + t) + G̃.
        let mut h: Vec<f64> = bare.iter().map(|g| -g).collect();
        for p in 0..n {
            h[p * n + p] += of.eps[p];
        }
        for p in 0..n {
            for i in 0..o {
                let x: f64 = (0..v)
                    .map(|a| h[p * n + n_occ + a] * of.t1[i * v + a])
                    .sum();
                h[p * n + f + i] += x;
            }
        }
        for a in 0..v {
            for k in 0..o {
                let t = of.t1[k * v + a];
                for s in 0..n {
                    h[(n_occ + a) * n + s] -= t * h[(f + k) * n + s];
                }
            }
        }
        let dressed = whole.coulomb_exchange(n_occ);
        h.iter_mut().zip(&dressed).for_each(|(h, g)| *h += g);
        let (act, vir) = ((f, o), (n_occ, v));
        // F_ps at [s, p], or at [p, s].
        let fock = |p: (usize, usize), s: (usize, usize), turned: bool| -> Vec<f64> {
            let (slow, fast) = if turned { (s, p) } else { (p, s) };
            (0..slow.1 * fast.1)
                .map(|at| {
                    let (x, y) = (slow.0 + at / fast.1, fast.0 + at % fast.1);
                    if turned { h[y * n + x] } else { h[x * n + y] }
                })
                .collect()
        };
        Dressed {
            vv: whole.block(vir, vir, false),
            vv_t: whole.block(vir, vir, true),
            ov: whole.block(act, vir, false),
            ov_t: whole.block(act, vir, true),
            oo: whole.block(act, act, true),
            vo: whole.block(vir, act, true),
            f_ov: fock(act, vir, false),
            f_vv: fock(vir, vir, false),
            f_oo: fock(act, act, true),
        }
    }
}
