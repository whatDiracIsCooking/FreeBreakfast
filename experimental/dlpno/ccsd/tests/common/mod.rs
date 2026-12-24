//! What the oracle comparisons share: seeded random orthogonal matrices and
//! amplitudes, a molecule's undressed dense integrals, and a [`Case`], the
//! molecule at zero thresholds with each pair's space any complete basis.

#![allow(dead_code)] // Each test file uses its own part.

use fb_dlpno_ccsd::dense::Block::{Occ, Vir};
use fb_dlpno_ccsd::dense::{Amplitudes, Integrals, dress};
use fb_dlpno_ccsd::dress::{FockBlocks, swapped};
use fb_dlpno_ccsd::linalg::{eigh, inverse_sqrt, matmul, par_matmul, transposed};
use fb_dlpno_ccsd::pairs::{Pairs, classify};
use fb_dlpno_ccsd::pno_integrals::{Bases, Blocks, PairBlocks, Source, Space};
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd::transform_vv::{PairIntegrals, transform_vv};
use fb_dlpno_mp2::energy::{self, Orbitals};
use fb_dlpno_mp2::molecules::{self, Golden, TestMolecule};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;
use rayon::prelude::*;

pub fn rng(seed: u64) -> XorShiftRng {
    XorShiftRng::seed_from_u64(seed)
}

pub fn random(rng: &mut XorShiftRng, n: usize, scale: f64) -> Vec<f64> {
    (0..n).map(|_| rng.random_range(-scale..scale)).collect()
}

/// A random orthogonal `n × n` matrix: the eigenvectors of a random
/// symmetric one, orthonormalized once more to rounding.
pub fn orthogonal(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let x = random(rng, n * n, 1.0);
    let s: Vec<f64> = (0..n * n)
        .map(|at| x[at] + x[at / n + n * (at % n)])
        .collect();
    let (_, u) = eigh(&s, n).unwrap();
    let gram = matmul(&u, (n, n), true, &u, (n, n), false);
    let fix = inverse_sqrt(&gram, n).unwrap();
    matmul(&u, (n, n), false, &fix, (n, n), false)
}

/// Random amplitudes of a molecule's magnitude (elements up to 0.05), with
/// `t_ij^ab = t_ji^ba`.
pub fn amplitudes(rng: &mut XorShiftRng, o: usize, v: usize) -> Amplitudes {
    let t1 = random(rng, o * v, 0.05);
    let mut t2 = vec![0.0; o * o * v * v];
    for j in 0..o {
        for i in 0..=j {
            for b in 0..v {
                for a in 0..v {
                    let x = rng.random_range(-0.05..0.05);
                    t2[a + v * (b + v * (i + o * j))] = x;
                    t2[b + v * (a + v * (j + o * i))] = x;
                }
            }
        }
    }
    Amplitudes { o, v, t1, t2 }
}

pub fn diagonal(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    (0..n * n)
        .map(|at| {
            if at.is_multiple_of(n + 1) {
                values[at / n]
            } else {
                0.0
            }
        })
        .collect()
}

/// `molecule`'s undressed integrals in the golden's canonical orbitals.
pub fn canonical(molecule: &TestMolecule) -> Integrals {
    canonical_of(molecule, &molecule.golden().unwrap())
}

/// The same in `golden`'s, which may be an SCF computed here.
pub fn canonical_of(molecule: &TestMolecule, golden: &Golden) -> Integrals {
    Integrals::new(
        molecule,
        golden.valence(),
        golden.virtuals(),
        &diagonal(golden.valence_energies()),
        &diagonal(golden.virtual_energies()),
    )
    .unwrap()
}

pub fn norm(x: &[f64]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}

pub fn max_abs(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, x| f64::max(m, x.abs()))
}

/// `‖a − b‖ / ‖b‖`.
pub fn relative(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let difference: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    norm(&difference) / norm(b)
}

/// A molecule at zero thresholds: every pair strong, every PAO domain the
/// whole virtual space, every fitting domain the whole set, with the
/// oracle's integrals in the same LMOs and the canonical virtuals.
pub struct Case {
    pub orbitals: Orbitals,
    pub pairs: Pairs,
    pub like: PairIntegrals,
    pub dense: Integrals,
}

/// What the pairs' and the singles' bases are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Basis {
    /// Each its own seeded random orthonormal basis of the virtual space.
    Random(u64),
    /// Each the canonical virtuals, the oracle's.
    Same,
}

impl Case {
    pub fn new(name: &str) -> Case {
        let molecule = molecules::load(name).unwrap();
        let orbitals = energy::orbitals(&molecule).unwrap();
        let pairs = classify(&orbitals, &CcsdThresholds::zero()).unwrap();
        let like = transform_vv(&orbitals, &pairs.domains);
        let canonical = canonical_of(&molecule, &orbitals.reference);
        let o = canonical.o;
        let u_occ = metric_product(
            &orbitals,
            orbitals.reference.valence(),
            &orbitals.lmos.coefficients,
        );
        let v = canonical.v;
        let dense = canonical.rotated(&u_occ, &diagonal(&vec![1.0; v]));
        assert_eq!(o, orbitals.n_lmo());
        Case {
            orbitals,
            pairs,
            like,
            dense,
        }
    }

    pub fn source(&self) -> Source<'_> {
        Source {
            metric: &self.orbitals.metric,
            slabs: &self.pairs.transformed.slabs,
            like: &self.like,
        }
    }

    /// The bases of every pair and LMO.
    pub fn bases(&self, basis: Basis) -> Bases {
        let mut seed = match basis {
            Basis::Random(seed) => rng(seed),
            Basis::Same => rng(0),
        };
        let n = self.orbitals.n_lmo();
        let mut space = |p: usize| self.space(basis, &mut seed, p);
        let pairs = self.pairs.domains.pairs.clone();
        let pair = (0..pairs.len()).map(&mut space).collect();
        let single = (0..n)
            .map(|i| space(self.pairs.domains.pair(i, i).unwrap()))
            .collect();
        Bases::new(&self.orbitals.paos, pairs, pair, single)
    }

    /// A `basis` of the whole virtual space over pair p's PAOs, a random one
    /// the next of `seed`.
    pub fn space(&self, basis: Basis, seed: &mut XorShiftRng, p: usize) -> Space {
        let v = self.dense.v;
        let domain = &self.pairs.states[p].domain;
        let d = (domain.paos.len(), domain.len());
        assert_eq!(d.1, v, "the domain is the whole virtual space");
        let plain = Space::new(
            &self.orbitals.paos,
            domain.paos.clone(),
            domain.transform.clone(),
        );
        let r = match basis {
            Basis::Random(_) => orthogonal(seed, v),
            Basis::Same => transposed(&self.in_canonical(&plain), (v, v)),
        };
        let q = matmul(&plain.q, d, false, &r, (v, v), false);
        Space::new(&self.orbitals.paos, plain.paos, q)
    }

    /// The space's orbitals in the canonical virtuals, `v × len`.
    pub fn in_canonical(&self, space: &Space) -> Vec<f64> {
        let nao = self.orbitals.nao();
        let all = &self.orbitals.paos.coefficients;
        let c: Vec<f64> = space
            .paos
            .iter()
            .flat_map(|p| all[nao * p..nao * (p + 1)].iter())
            .copied()
            .collect();
        let (np, n) = (space.paos.len(), space.len());
        let c = matmul(&c, (nao, np), false, &space.q, (np, n), false);
        metric_product(&self.orbitals, self.orbitals.reference.virtuals(), &c)
    }

    pub fn blocks(&self, bases: &Bases, p: usize) -> PairBlocks {
        let aux = self.pairs.domains.pair_aux.row(p);
        let (pair, occ) = (bases.pairs[p], &bases.occ[p]);
        self.source()
            .blocks(pair, &bases.pair[p], occ, aux)
            .unwrap()
    }
}

/// The oracle's amplitudes `t` in the bases: `t1` per LMO in its singles
/// space, `t2` per pair in its own.
pub fn in_bases(case: &Case, bases: &Bases, t: &Amplitudes) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let v = t.v;
    let singles = bases.single.iter().enumerate().map(|(i, space)| {
        let u = case.in_canonical(space);
        matmul(&u, (v, v), true, &t.t1[v * i..][..v], (v, 1), false)
    });
    let doubles = bases
        .pairs
        .iter()
        .zip(&bases.pair)
        .map(|(&[i, j], space)| in_space(&case.in_canonical(space), t.pair(i, j), v));
    (singles.collect(), doubles.collect())
}

/// `uᵀ x u`, all `v × v`.
pub fn in_space(u: &[f64], x: &[f64], v: usize) -> Vec<f64> {
    let half = matmul(x, (v, v), false, u, (v, v), false);
    matmul(u, (v, v), true, &half, (v, v), false)
}

/// `aᵀ S b` of two sets of columns over the AOs.
fn metric_product(orbitals: &Orbitals, a: &[f64], b: &[f64]) -> Vec<f64> {
    let nao = orbitals.nao();
    let (na, nb) = (a.len() / nao, b.len() / nao);
    let sb = matmul(
        &orbitals.reference.s,
        (nao, nao),
        false,
        b,
        (nao, nb),
        false,
    );
    matmul(a, (nao, na), true, &sb, (nao, nb), false)
}

/// `x`, whose last index runs over `blocks` equal parts, cut to the parts
/// `keep`.
fn parts<const E: usize>(x: &[f64], blocks: usize, keep: [usize; E]) -> Vec<f64> {
    let size = x.len() / blocks;
    keep.iter()
        .flat_map(|&e| x[size * e..][..size].iter())
        .copied()
        .collect()
}

/// [`oracle_blocks_in`] of pair p, in its basis.
pub fn oracle_blocks(
    case: &Case,
    bases: &Bases,
    d: &Integrals,
    p: usize,
) -> (PairBlocks, FockBlocks) {
    oracle_blocks_in(d, bases.pairs[p], &case.in_canonical(&bases.pair[p]))
}

/// The blocks and Fock blocks of the ends `pair` cut from the oracle's
/// integrals `d` (dressed or not), in the virtual basis `u` (`v × v`): what
/// the residual's terms take. No metric.
pub fn oracle_blocks_in<const E: usize>(
    d: &Integrals,
    pair: [usize; E],
    u: &[f64],
) -> (Blocks<E>, FockBlocks) {
    let (naux, o, v) = (d.naux, d.o, d.v);
    let last = |x: &[f64]| par_matmul(x, (x.len() / v, v), false, u, (v, v));
    let oo = d.b_block(Occ, Occ);
    let ov = swapped(&last(&d.b_block(Occ, Vir)), naux, o);
    let vo = swapped(&last(&swapped(&d.b_block(Vir, Occ), naux, v)), naux, o);
    let vv = swapped(&last(&d.b_block(Vir, Vir)), naux, v);
    let vv = swapped(&last(&vv), naux, v);
    let blocks = Blocks {
        pair,
        ends: pair,
        occ: (0..o).collect(),
        aux: (0..naux).collect(),
        n: v,
        metric: Vec::new(),
        oo: parts(&oo, o, pair),
        eo: parts(&swapped(&oo, naux, o), o, pair),
        vo: parts(&vo, o, pair),
        ov,
        vv,
    };
    let f_vv = matmul(&d.fock_block(Vir, Vir), (v, v), false, u, (v, v), false);
    let f_vo = matmul(u, (v, v), true, &d.fock_block(Vir, Occ), (v, o), false);
    let fock = FockBlocks {
        oo: parts(&d.fock_block(Occ, Occ), o, pair),
        ov: matmul(&d.fock_block(Occ, Vir), (o, v), false, u, (v, v), false),
        vv: matmul(u, (v, v), true, &f_vv, (v, v), false),
        vo: parts(&f_vo, o, pair),
    };
    (blocks, fock)
}

/// Seeded random amplitudes and the oracle's dressed integrals at them, in
/// a case's bases: the setting of every residual term's test.
pub struct Setting {
    pub case: Case,
    pub bases: Bases,
    pub t: Amplitudes,
    pub dressed: Integrals,
    /// `t` in the bases, the doubles.
    pub t2: Vec<Vec<f64>>,
}

impl Setting {
    pub fn new(name: &str, basis: Basis) -> Setting {
        let case = Case::new(name);
        let bases = case.bases(basis);
        let t = amplitudes(&mut rng(5738), case.dense.o, case.dense.v);
        let dressed = dress(&case.dense, &t.t1);
        let (_, t2) = in_bases(&case, &bases, &t);
        Setting {
            case,
            bases,
            t,
            dressed,
            t2,
        }
    }

    /// `f` of every pair, its dressed blocks and its doubles, a pair at a time:
    /// butane's together are 6 GB.
    pub fn each<T: Send>(
        &self,
        f: impl Fn(usize, &PairBlocks, &FockBlocks, &[f64]) -> T + Sync,
    ) -> Vec<T> {
        let pairs = 0..self.bases.pairs.len();
        let one = |p: usize| {
            let (blocks, fock) = oracle_blocks(&self.case, &self.bases, &self.dressed, p);
            f(p, &blocks, &fock, &self.t2[p])
        };
        pairs.into_par_iter().map(one).collect()
    }

    /// The doubles term `got`, per pair in its basis, against the oracle's
    /// `want`: `‖Δ‖ / ‖want‖` of the worst pair.
    pub fn doubles_error(&self, got: &[Vec<f64>], want: &[f64]) -> f64 {
        let (o, v) = (self.t.o, self.t.v);
        let pairs = self.bases.pairs.iter().zip(&self.bases.pair).zip(got);
        pairs.fold(0.0, |worst, ((&[i, j], space), got)| {
            let u = self.case.in_canonical(space);
            let want = in_space(&u, &want[v * v * (i + o * j)..][..v * v], v);
            f64::max(worst, relative(got, &want))
        })
    }
}

/// The bar of every residual term, relative to its norm: rounding of O(1)
/// contractions through orthogonal projections.
pub const TERM_BAR: f64 = 1e-10;

/// Runs `error` on the dimer and on butane, in random bases and in the
/// oracle's own, and holds each to [`TERM_BAR`].
pub fn check_term(term: &str, error: impl Fn(&Setting) -> f64) {
    for (name, basis) in [
        ("h2o_dimer", Basis::Same),
        ("h2o_dimer", Basis::Random(1)),
        ("butane", Basis::Same),
        ("butane", Basis::Random(2)),
    ] {
        let error = error(&Setting::new(name, basis));
        println!("{term}, {name}, {basis:?}: {error:.2e} relative, bar {TERM_BAR:e}");
        assert!(error <= TERM_BAR);
    }
}
