//! What the checks of the two first-order solves share (#6594): the inputs of
//! a converged point's equations moved along a seeded direction, and the weak
//! pairs' equation solved where they have moved.
//!
//! **The direction** is random in every input and keeps what ties them, so
//! that `R_ii` stays symmetric and the equations are those of some molecule:
//! `B_ac`, every Fock block and `F_ij` are symmetric; `eo` is `oo`, `vo` the
//! ends of `ov`, and a diagonal pair's two ends are one; a Fock block's `oo`
//! and `F_ii` are `F_ij`'s, and `(ia|jb)` is made of the moved blocks. A
//! set's Cholesky factor moves by `L N`, N a lower triangle of norm about one,
//! so nothing here turns in a frame. A weak pair's exchange block moves too.

use fb_dlpno_ccsd::energy::{Amplitudes, Equations};
use fb_dlpno_ccsd::linalg::{add, eigh, matmul, transposed};
use fb_dlpno_ccsd::pno_integrals::PairBlocks;
use fb_dlpno_ccsd_gradient::adjoint::SpacesAdjoint;
use fb_dlpno_ccsd_hessian::residual::InputsTangent;
use rand_xorshift::XorShiftRng;

use crate::common::{Arrays, overlaps, random, randomized, symmetric, with_overlaps};

/// The step of [`difference`] along directions of the inputs' size.
pub const STEP: f64 = 2.5e-3;

/// A direction in the inputs.
pub struct Direction {
    pairs: Vec<PairBlocks>,
    singles: Vec<PairBlocks>,
    spaces: SpacesAdjoint,
    lmo_fock: Vec<f64>,
    slabs: Vec<Vec<f64>>,
    /// `k^v` of every weak pair, empty for a strong one.
    pub exchange: Vec<Vec<f64>>,
}

impl Direction {
    /// Random elements below `scale`.
    pub fn new(rng: &mut XorShiftRng, eq: &Equations, scale: f64) -> Direction {
        let mut spaces = randomized(rng, &SpacesAdjoint::zeros(&eq.bases), scale);
        for f in spaces.pair_fock.iter_mut().chain(&mut spaces.single_fock) {
            *f = symmetric(rng, f.len().isqrt(), scale);
        }
        let mut sets = |of: &[(PairBlocks, _)]| -> Vec<PairBlocks> {
            of.iter().map(|(b, _)| blocks(rng, b, scale)).collect()
        };
        let (pairs, singles) = (sets(&eq.pairs), sets(&eq.singles));
        let slabs = eq.slabs.iter().map(|s| random(rng, s.values.len(), scale));
        let slabs = slabs.collect();
        let spaces_of = eq.bases.pair.iter().zip(&eq.strong);
        let exchange = spaces_of.map(|(s, &strong)| {
            let n = if strong { 0 } else { s.len() };
            random(rng, n * n, scale)
        });
        Direction {
            exchange: exchange.collect(),
            pairs,
            singles,
            spaces,
            lmo_fock: symmetric(rng, eq.bases.n_lmo, scale),
            slabs,
        }
    }

    pub fn tangent(&self) -> InputsTangent<'_> {
        InputsTangent {
            pairs: &self.pairs,
            singles: &self.singles,
            spaces: &self.spaces,
            lmo_fock: &self.lmo_fock,
            slabs: &self.slabs,
        }
    }

    /// The equations moved by h.
    pub fn moved(&self, eq: &Equations, h: f64) -> Equations {
        let mut spaces = overlaps(eq);
        for (x, v) in spaces.arrays_mut().into_iter().zip(self.spaces.arrays()) {
            add(x, h, v);
        }
        let mut out = with_overlaps(eq, &spaces);
        let n_lmo = eq.bases.n_lmo;
        let sets = out.pairs.iter_mut().chain(&mut out.singles);
        for ((blocks, fock), v) in sets.zip(self.pairs.iter().chain(&self.singles)) {
            for (x, v) in blocks.arrays_mut().into_iter().zip(v.arrays()) {
                add(x, h, v);
            }
            add(&mut blocks.metric, h, &v.metric);
            let ends = fock.oo.chunks_exact_mut(blocks.occ.len());
            for (&e, x) in blocks.pair.iter().zip(ends) {
                for (&k, x) in blocks.occ.iter().zip(x) {
                    *x += h * self.lmo_fock[k + n_lmo * e];
                }
            }
        }
        for (slab, v) in out.slabs.iter_mut().zip(&self.slabs) {
            add(&mut slab.values, h, v);
        }
        for (i, x) in out.fock_diagonal.iter_mut().enumerate() {
            *x += h * self.lmo_fock[i + n_lmo * i];
        }
        for (x, (blocks, _)) in out.exchange.iter_mut().zip(&out.pairs) {
            if !x.is_empty() {
                *x = blocks.exchange();
            }
        }
        out
    }

    /// The weak pairs' amplitudes in [`Direction::moved`]'s equations, from
    /// the reference's `t`, whose exchange blocks are what it solves for; a
    /// strong pair's are `t`'s.
    pub fn weak(&self, eq: &Equations, moved: &Equations, t: &Amplitudes, h: f64) -> Amplitudes {
        let mut out = t.clone();
        for p in (0..eq.pairs.len()).filter(|&p| !eq.strong[p]) {
            // k = −(f t + t f − (F_ii + F_jj) t).
            let mut k = weak_operator(eq, p, &t.t2[p]);
            k.iter_mut().for_each(|x| *x = -*x);
            add(&mut k, h, &self.exchange[p]);
            out.t2[p] = weak_solution(moved, p, &k);
        }
        out
    }
}

/// A set's blocks' direction.
fn blocks(rng: &mut XorShiftRng, blocks: &PairBlocks, scale: f64) -> PairBlocks {
    let (nk, n) = (blocks.naux(), blocks.n);
    let mut v = randomized(rng, blocks, scale);
    // Each K's B_ac.
    let turned: Vec<f64> = (0..n * n)
        .flat_map(|at| v.vv[nk * (at / n + n * (at % n))..][..nk].to_vec())
        .collect();
    add(&mut v.vv, 1.0, &turned);
    v.vv.iter_mut().for_each(|x| *x *= 0.5);
    let [i, j] = blocks.ends;
    if i == j {
        let one = v.oo.len() / 2;
        v.oo.copy_within(..one, one);
    }
    v.eo.clone_from(&v.oo);
    v.vo = [v.ov_of(i), v.ov_of(j)].concat();

    let lower = |mut x: Vec<f64>| {
        for (column, x) in x.chunks_exact_mut(nk).enumerate() {
            x[..column].fill(0.0);
        }
        x
    };
    let turn = lower(random(rng, nk * nk, 1.0 / (nk as f64).sqrt()));
    let factor = lower(blocks.metric.clone());
    v.metric = matmul(&factor, (nk, nk), false, &turn, (nk, nk), false);
    v
}

/// `f x + x f − (F_ii + F_jj) x` of pair p.
pub fn weak_operator(eq: &Equations, p: usize, x: &[f64]) -> Vec<f64> {
    let (f, square) = (
        &eq.bases.pair[p].fock,
        (eq.bases.pair[p].len(), eq.bases.pair[p].len()),
    );
    let [i, j] = eq.bases.pairs[p];
    let mut out = matmul(f, square, false, x, square, false);
    add(&mut out, 1.0, &matmul(x, square, false, f, square, false));
    add(&mut out, -(eq.fock_diagonal[i] + eq.fock_diagonal[j]), x);
    out
}

/// The x of `s + f x + x f − (F_ii + F_jj) x = 0`, f whole: through its
/// eigenbasis.
pub fn weak_solution(eq: &Equations, p: usize, s: &[f64]) -> Vec<f64> {
    let n = eq.bases.pair[p].len();
    let square = (n, n);
    let [i, j] = eq.bases.pairs[p];
    let shift = eq.fock_diagonal[i] + eq.fock_diagonal[j];
    let (e, u) = eigh(&eq.bases.pair[p].fock, n).unwrap();
    let half = matmul(&u, square, true, s, square, false);
    let mut x = matmul(&half, square, false, &u, square, false);
    for (at, x) in x.iter_mut().enumerate() {
        *x /= shift - e[at % n] - e[at / n];
    }
    let half = matmul(&u, square, false, &x, square, false);
    transposed(
        &matmul(&u, square, false, &transposed(&half, square), square, false),
        square,
    )
}

/// The four-point central difference of `value` at 0 in steps of [`STEP`].
pub fn difference(value: impl Fn(f64) -> Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let mut out: Vec<Vec<f64>> = Vec::new();
    for (steps, weight) in [(1.0, 8.0), (-1.0, -8.0), (2.0, -1.0), (-2.0, 1.0)] {
        let at = value(steps * STEP);
        if out.is_empty() {
            out = at.iter().map(|x| vec![0.0; x.len()]).collect();
        }
        for (out, x) in out.iter_mut().zip(&at) {
            add(out, weight / (12.0 * STEP), x);
        }
    }
    out
}

/// `x` as the comparison takes it: the singles, the strong pairs' doubles and
/// the weak ones', an array each.
pub fn classes(eq: &Equations, x: &Amplitudes) -> Vec<Vec<f64>> {
    let of = |strong: bool| -> Vec<f64> {
        let pairs = x.t2.iter().zip(&eq.strong).filter(|x| *x.1 == strong);
        pairs.flat_map(|x| x.0.iter().copied()).collect()
    };
    vec![x.t1.concat(), of(true), of(false)]
}
