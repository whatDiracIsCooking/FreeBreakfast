//! What a change of the triples residual does to the energy, to first order,
//! on `h2o_dimer` in the default spaces: how a term's projections are judged
//! before there is a solver.
//!
//! The amplitudes are the oracle's CCSD singles and doubles and the (T0)
//! triples of them, `t = −W / Δ`, each projected into its PNOs or TNOs, and
//! the integrals are dressed by those singles. A change `δR` of the residual
//! changes t by `−δR / Δ`, and the (T0) energy, which is quadratic in t, by
//!
//! `δE = 2 Σ_{i ≤ j ≤ k} (2 − δ_ij − δ_jk) Σ_abc δR_ijk^abc t̂_ijk^abc`.

#![allow(dead_code)] // Each test file uses its own part.

use fb_dlpno_ccsd::dense::{self as oracle, Integrals};
use fb_dlpno_ccsd::linalg::{matmul, transposed};
use fb_dlpno_ccsd::pno_integrals::Space;
use fb_dlpno_ccsdt::dense::{self, fully_spin_summed, t0_energy};
use fb_dlpno_ccsdt::goldens::triple_index;
use fb_dlpno_ccsdt::overlaps::carried;
use fb_dlpno_ccsdt::thresholds::CcsdtThresholds;
use rayon::prelude::*;

use crate::common::Defaults;
use crate::common::ccsd::{Basis, Case, rng};

/// `uᵀ` on every index of the `v`-dimensional `x`, `u` of `v` rows.
pub fn into_space<const N: usize>(u: &[f64], x: &[f64], v: usize) -> Vec<f64> {
    let n = u.len() / v;
    let s = transposed(u, (v, n));
    carried(x, [v; N], [Some((s.as_slice(), n)); N])
}

/// The amplitudes and integrals, and the spaces of one TNO cutoff.
pub struct FirstOrder {
    pub case: Case,
    /// The oracle's CCSD amplitudes.
    pub t: oracle::Amplitudes,
    /// The oracle's (T0) amplitudes.
    pub t_dense: dense::Triples,
    /// The (T0) energy in the whole virtual space, hartree.
    pub e_t0: f64,
    /// Whether each triple is strong: the largest (T0) energies that cover
    /// the default share of it.
    pub strong: Vec<bool>,
    pub dressed: Integrals,
    /// The default pairs, singles spaces and triples, `spaces` as
    /// [`FirstOrder::cut`] left them.
    pub defaults: Defaults,
    /// Per triple, its TNOs in the oracle's virtuals, `v × n`.
    pub u: Vec<Vec<f64>>,
    /// Per kept pair and per kept triple, the amplitudes in its space.
    pub t2: Vec<Vec<f64>>,
    pub t3: Vec<Vec<f64>>,
}

impl FirstOrder {
    pub fn new() -> FirstOrder {
        let case = Case::new("h2o_dimer");
        let t = oracle::solve(&case.dense, 1e-7).unwrap().amplitudes;
        let t0 = t0_energy(&case.dense, &t).unwrap();
        let dressed = oracle::dress(&case.dense, &t.t1);
        let defaults = Defaults::new("h2o_dimer");
        let v = case.dense.v;
        let energies: Vec<f64> = defaults
            .triples
            .triples
            .iter()
            .map(|t| t0.energies[triple_index(case.dense.o, t.lmos)])
            .collect();
        let mut order: Vec<usize> = (0..energies.len()).collect();
        order.sort_by(|&a, &b| energies[b].abs().total_cmp(&energies[a].abs()));
        let share = CcsdtThresholds::default().strong_fraction;
        let whole = energies.iter().map(|e| e.abs()).sum::<f64>();
        let (mut covered, mut strong) = (0.0, vec![false; energies.len()]);
        for t in order {
            strong[t] = covered < share * whole;
            covered += energies[t].abs();
        }
        let pairs = defaults.bases.pairs.iter().zip(&defaults.bases.pair);
        let t2 = pairs
            .map(|(&[i, j], s)| into_space::<2>(&case.in_canonical(s), t.pair(i, j), v))
            .collect();
        let mut out = FirstOrder {
            e_t0: t0.energies.iter().sum(),
            strong,
            t_dense: t0.amplitudes,
            case,
            t,
            dressed,
            defaults,
            u: Vec::new(),
            t2,
            t3: Vec::new(),
        };
        out.cut(1.0);
        out
    }

    /// The default cutoffs of the iterated TNOs times `scale`, the strong
    /// triples' and the weak ones', from the SC-LMP2 doubles.
    pub fn cut(&mut self, scale: f64) {
        let of = CcsdtThresholds::default();
        let cutoffs = [of.tno_weak_scale, of.tno_strong_scale].map(|x| scale * x * of.t_cut_tno);
        let of = &self.defaults;
        let paos = &of.orbitals.paos;
        let spaces = (0..of.triples.len()).into_par_iter().map(|t| {
            let density = of.triples.density(t, paos, &of.bases.pair, &of.t2);
            let cutoff = cutoffs[usize::from(self.strong[t])];
            density.unwrap().tnos(paos, cutoff).unwrap()
        });
        self.defaults.spaces = spaces.collect();
        self.project();
    }

    fn project(&mut self) {
        let spaces = &self.defaults.spaces;
        self.u = spaces.iter().map(|s| self.case.in_canonical(s)).collect();
        let triples = self.defaults.triples.triples.par_iter().zip(&self.u);
        self.t3 = triples
            .map(|(triple, u)| {
                let [i, j, k] = triple.lmos;
                into_space::<3>(u, self.t_dense.block(i, j, k), self.case.dense.v)
            })
            .collect();
    }

    /// The oracle's virtuals as a space over every PAO.
    pub fn whole(&self) -> Space {
        self.case.space(Basis::Same, &mut rng(0), 0)
    }

    /// The columns of `space` projected onto triple `t`'s TNOs.
    pub fn projected(&self, space: &Space, t: usize) -> Space {
        let (v, u) = (self.case.dense.v, &self.u[t]);
        let d = (v, u.len() / v);
        let p = matmul(u, d, false, u, d, true);
        Space {
            q: matmul(&space.q, (space.paos.len(), v), false, &p, (v, v), false),
            ..space.clone()
        }
    }

    /// Triple `t`'s share of `δE`, `change` and the amplitudes `x` in one
    /// space.
    pub fn energy(&self, t: usize, change: &[f64], x: &[f64]) -> f64 {
        let [i, j, k] = self.defaults.triples.triples[t].lmos;
        let weight = 2.0 - f64::from(u8::from(i == j)) - f64::from(u8::from(j == k));
        let n = (1..).find(|n: &usize| n.pow(3) >= x.len()).unwrap();
        let hat = fully_spin_summed(x, n);
        2.0 * weight * change.iter().zip(&hat).map(|(r, t)| r * t).sum::<f64>()
    }

    /// `δE` of a whole term of the oracle's at the whole amplitudes.
    pub fn dense_energy(&self, term: &dense::Triples) -> f64 {
        let triples = self.defaults.triples.triples.iter().enumerate();
        triples
            .map(|(t, triple)| {
                let [i, j, k] = triple.lmos;
                self.energy(t, term.block(i, j, k), self.t_dense.block(i, j, k))
            })
            .sum()
    }
}
