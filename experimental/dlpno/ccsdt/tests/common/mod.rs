//! What the triples' tests share, beside `../ccsd`'s own helpers ([`ccsd`]):
//!
//! - [`Complete`]: a molecule at zero thresholds, each pair, singles space
//!   and triple in a complete basis of its own;
//! - [`Setting`]: seeded random amplitudes there and the oracle's dressed
//!   integrals at them, what a residual term is compared in;
//! - [`check_term`]: a triples term against the oracle's, on both molecules
//!   and in both kinds of bases;
//! - [`Defaults`]: a molecule's triples at the default thresholds.

#![allow(dead_code)] // Each test file uses its own part.

use std::ops::Deref;

use fb_dlpno_ccsd::dense::{self as oracle, Integrals};
use fb_dlpno_ccsd::dress::FockBlocks;
use fb_dlpno_ccsd::linalg::{matmul, transposed};
use fb_dlpno_ccsd::pairs::{Pairs, classify};
use fb_dlpno_ccsd::pno_integrals::{Bases, PairBlocks, Source, Space, singles_space};
use fb_dlpno_ccsd::transform_vv::PairIntegrals;
use fb_dlpno_ccsdt::blocks::TripleBlocks;
use fb_dlpno_ccsdt::dense::{self, random_amplitudes};
use fb_dlpno_ccsdt::overlaps::{Overlaps, carried};
use fb_dlpno_ccsdt::thresholds::CcsdtThresholds;
use fb_dlpno_ccsdt::triples::Triples;
use fb_dlpno_mp2::energy::{self, Orbitals};
use fb_dlpno_mp2::molecules;
use rayon::prelude::*;

#[path = "../../../ccsd/tests/common/mod.rs"]
pub mod ccsd;

use ccsd::{Basis, Case, in_bases, in_space, max_abs, oracle_blocks, oracle_blocks_in, relative};

/// `max |a − b|`.
pub fn difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    max_abs(&a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<_>>())
}

/// A molecule at zero thresholds, each pair, singles space and triple in its
/// own basis of the whole virtual space, or each in the oracle's.
pub struct Complete {
    pub case: Case,
    pub bases: Bases,
    pub triples: Triples,
    /// Per triple.
    pub spaces: Vec<Space>,
    /// Per triple, its orbitals in the oracle's virtuals, `v × v`.
    pub u: Vec<Vec<f64>>,
}

impl Complete {
    pub fn new(name: &str, basis: Basis) -> Complete {
        let case = Case::new(name);
        let bases = case.bases(basis);
        let triples = Triples::new(&case.orbitals, &case.pairs, &CcsdtThresholds::zero()).unwrap();
        // Another stream than the pairs'.
        let mut seed = ccsd::rng(match basis {
            Basis::Random(seed) => seed + (1 << 32),
            Basis::Same => 0,
        });
        let spaces: Vec<Space> = triples
            .triples
            .iter()
            .map(|t| {
                let space = case.space(basis, &mut seed, t.pairs[0]);
                assert_eq!(space.paos, t.paos);
                space
            })
            .collect();
        let u = spaces.iter().map(|s| case.in_canonical(s)).collect();
        Complete {
            case,
            bases,
            triples,
            spaces,
            u,
        }
    }

    pub fn overlaps(&self) -> Overlaps<'_> {
        Overlaps::new(
            &self.case.orbitals.paos,
            &self.bases,
            &self.triples,
            &self.spaces,
        )
    }

    /// Triple `t`'s blocks and Fock blocks cut from the oracle's integrals
    /// `d`, dressed or not: no metric.
    pub fn oracle_blocks(&self, d: &Integrals, t: usize) -> (TripleBlocks, FockBlocks) {
        oracle_blocks_in(d, self.triples.triples[t].lmos, &self.u[t])
    }

    /// Triple `t`'s block of the oracle's `x` in its own basis, as the
    /// modules store one: `x_ijk^abc` at `a + n (b + n c)`, i ≤ j ≤ k.
    pub fn block(&self, x: &dense::Triples, t: usize) -> Vec<f64> {
        let [i, j, k] = self.triples.triples[t].lmos;
        let v = x.v;
        let into = transposed(&self.u[t], (v, v));
        carried(x.block(i, j, k), [v; 3], [Some((into.as_slice(), v)); 3])
    }
}

/// Seeded random amplitudes in a [`Complete`]'s bases, and the oracle's
/// integrals dressed by their singles.
pub struct Setting {
    pub complete: Complete,
    /// The oracle's singles and doubles.
    pub t: oracle::Amplitudes,
    /// The oracle's triples: the simultaneous permutations' symmetry, no
    /// totally symmetric part.
    pub t_dense: dense::Triples,
    /// `dress(&case.dense, &t.t1)`.
    pub dressed: Integrals,
    /// Per LMO, its singles in its space.
    pub t1: Vec<Vec<f64>>,
    /// Per kept pair, its doubles in its space.
    pub t2: Vec<Vec<f64>>,
    /// Per kept triple, its amplitudes in its space.
    pub t3: Vec<Vec<f64>>,
}

impl Deref for Setting {
    type Target = Complete;
    fn deref(&self) -> &Complete {
        &self.complete
    }
}

impl Setting {
    pub fn new(name: &str, basis: Basis) -> Setting {
        let complete = Complete::new(name, basis);
        let case = &complete.case;
        let (t, t_dense) = random_amplitudes(case.dense.o, case.dense.v, 0.05, 6241);
        let dressed = oracle::dress(&case.dense, &t.t1);
        let (t1, t2) = in_bases(case, &complete.bases, &t);
        let t3 = (0..complete.triples.len())
            .into_par_iter()
            .map(|at| complete.block(&t_dense, at))
            .collect();
        Setting {
            complete,
            t,
            t_dense,
            dressed,
            t1,
            t2,
            t3,
        }
    }

    /// Triple `t`'s blocks and Fock blocks, dressed by the oracle.
    pub fn blocks(&self, t: usize) -> (TripleBlocks, FockBlocks) {
        self.oracle_blocks(&self.dressed, t)
    }

    /// Pair `p`'s, the same.
    pub fn pair_blocks(&self, p: usize) -> (PairBlocks, FockBlocks) {
        oracle_blocks(&self.case, &self.bases, &self.dressed, p)
    }

    /// `f` of every triple with its dressed blocks, in the triples' order,
    /// the blocks of one triple a thread in memory.
    pub fn each<T: Send>(
        &self,
        f: impl Fn(usize, &TripleBlocks, &FockBlocks) -> T + Sync,
    ) -> Vec<T> {
        let one = |t: usize| {
            let (blocks, fock) = self.blocks(t);
            f(t, &blocks, &fock)
        };
        (0..self.triples.len()).into_par_iter().map(one).collect()
    }

    /// `got`, a block per triple in its basis, against the oracle's `want`:
    /// `‖Δ‖ / ‖want‖` of the worst triple. `got` is a whole term, `Π S`
    /// applied as `want` has them.
    pub fn triples_error(&self, got: &[Vec<f64>], want: &dense::Triples) -> f64 {
        assert_eq!(got.len(), self.triples.len());
        let errors = got.par_iter().enumerate();
        errors
            .map(|(t, got)| relative(got, &self.block(want, t)))
            .reduce(|| 0.0, f64::max)
    }

    /// The same for the doubles, a block per kept pair against `want`, laid
    /// out as `t.t2`.
    pub fn doubles_error(&self, got: &[Vec<f64>], want: &[f64]) -> f64 {
        let (o, v) = (self.t.o, self.t.v);
        assert_eq!(got.len(), self.bases.pairs.len());
        let pairs = self.bases.pairs.iter().zip(&self.bases.pair).zip(got);
        pairs.fold(0.0, |worst, ((&[i, j], space), got)| {
            let u = self.case.in_canonical(space);
            let want = in_space(&u, &want[v * v * (i + o * j)..][..v * v], v);
            f64::max(worst, relative(got, &want))
        })
    }

    /// The same for the singles, one vector per LMO against `want`, laid out
    /// as `t.t1`.
    pub fn singles_error(&self, got: &[Vec<f64>], want: &[f64]) -> f64 {
        let v = self.t.v;
        assert_eq!(got.len(), self.bases.single.len());
        let singles = self.bases.single.iter().zip(got).enumerate();
        singles.fold(0.0, |worst, (i, (space, got))| {
            let u = self.case.in_canonical(space);
            let want = matmul(&u, (v, v), true, &want[v * i..][..v], (v, 1), false);
            f64::max(worst, relative(got, &want))
        })
    }
}

/// The bar of every residual term, relative to its norm: rounding of O(1)
/// contractions through orthogonal projections.
pub const TERM_BAR: f64 = 1e-10;

/// Runs `error` on water and its dimer, in random bases and in the oracle's
/// own, and holds each to [`TERM_BAR`].
pub fn check_term(term: &str, error: impl Fn(&Setting) -> f64) {
    for (name, basis) in [
        ("h2o", Basis::Same),
        ("h2o", Basis::Random(1)),
        ("h2o_dimer", Basis::Same),
        ("h2o_dimer", Basis::Random(2)),
    ] {
        let error = error(&Setting::new(name, basis));
        println!("{term}, {name}, {basis:?}: {error:.2e} relative, bar {TERM_BAR:e}");
        assert!(error <= TERM_BAR);
    }
}

/// A molecule at the default thresholds: the pairs' PNOs, the singles spaces
/// and the iterated strong triples' TNOs, from the SC-LMP2 doubles.
pub struct Defaults {
    pub orbitals: Orbitals,
    pub pairs: Pairs,
    pub bases: Bases,
    /// Per kept pair, its SC-LMP2 doubles.
    pub t2: Vec<Vec<f64>>,
    pub triples: Triples,
    pub spaces: Vec<Space>,
}

impl Defaults {
    pub fn new(name: &str) -> Defaults {
        let thresholds = CcsdtThresholds::default();
        let orbitals = energy::orbitals(&molecules::load(name).unwrap()).unwrap();
        let pairs = classify(&orbitals, &thresholds.ccsd).unwrap();
        let paos = &orbitals.paos;
        let states = pairs.states.iter();
        let pair: Vec<Space> = states
            .map(|s| Space::new(paos, s.domain.paos.clone(), s.q.clone()))
            .collect();
        let t2: Vec<Vec<f64>> = (0..pair.len())
            .map(|p| pairs.amplitudes(&orbitals, p))
            .collect();
        let singles_cut = thresholds.ccsd.singles_pno_scale * thresholds.ccsd.mp2.t_cut_pno;
        let single = pairs
            .states
            .iter()
            .filter(|s| s.pair[0] == s.pair[1])
            .map(|s| singles_space(&orbitals, s, singles_cut).unwrap())
            .collect();
        let triples = Triples::new(&orbitals, &pairs, &thresholds).unwrap();
        let cutoff = thresholds.tno_strong_scale * thresholds.t_cut_tno;
        let spaces = (0..triples.len())
            .into_par_iter()
            .map(|t| {
                let density = triples.density(t, paos, &pair, &t2).unwrap();
                density.tnos(paos, cutoff).unwrap()
            })
            .collect();
        let bases = Bases::new(paos, pairs.domains.pairs.clone(), pair, single);
        Defaults {
            orbitals,
            pairs,
            bases,
            t2,
            triples,
            spaces,
        }
    }

    pub fn overlaps(&self) -> Overlaps<'_> {
        Overlaps::new(
            &self.orbitals.paos,
            &self.bases,
            &self.triples,
            &self.spaces,
        )
    }
    /// The integrals blocks are cut from; `like` is `transform_vv(&orbitals,
    /// &pairs.domains)`.
    pub fn source<'a>(&'a self, like: &'a PairIntegrals) -> Source<'a> {
        Source {
            metric: &self.orbitals.metric,
            slabs: &self.pairs.transformed.slabs,
            like,
        }
    }
}
