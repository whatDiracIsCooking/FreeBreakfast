//! What the oracle comparisons share: seeded random orthogonal matrices and
//! amplitudes, a molecule's undressed dense integrals, and a [`Case`], the
//! molecule at zero thresholds with each pair's space any complete basis.

#![allow(dead_code)] // Each test file uses its own part.

use fb_dlpno_ccsd::dense::{Amplitudes, Integrals};
use fb_dlpno_ccsd::linalg::{eigh, inverse_sqrt, matmul, par_matmul, transposed};
use fb_dlpno_ccsd::pairs::{Pairs, classify};
use fb_dlpno_ccsd::pno_integrals::{Bases, PairBlocks, Source, Space};
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd::transform_vv::{PairIntegrals, transform_vv};
use fb_dlpno_mp2::energy::{self, Orbitals};
use fb_dlpno_mp2::molecules::{self, Golden, TestMolecule};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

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
            orbitals: &self.orbitals,
            half: &self.pairs.transformed,
            like: &self.like,
        }
    }

    /// The bases of every pair and LMO.
    pub fn bases(&self, basis: Basis) -> Bases {
        let mut seed = match basis {
            Basis::Random(seed) => rng(seed),
            Basis::Same => rng(0),
        };
        let (v, n) = (self.dense.v, self.orbitals.n_lmo());
        let mut space = |p: usize| {
            let domain = &self.pairs.states[p].domain;
            let d = (domain.paos.len(), domain.len());
            assert_eq!(d.1, v, "the domain is the whole virtual space");
            let plain = Space::new(
                &self.orbitals.paos,
                domain.paos.clone(),
                domain.transform.clone(),
            );
            let r = match basis {
                Basis::Random(_) => orthogonal(&mut seed, v),
                Basis::Same => transposed(&self.in_canonical(&plain), (v, v)),
            };
            let q = matmul(&plain.q, d, false, &r, (v, v), false);
            Space::new(&self.orbitals.paos, plain.paos, q)
        };
        let pairs = self.pairs.domains.pairs.clone();
        let pair = (0..pairs.len()).map(&mut space).collect();
        let single = (0..n)
            .map(|i| space(self.pairs.domains.pair(i, i).unwrap()))
            .collect();
        Bases::new(&self.orbitals.paos, pairs, pair, single)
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

/// `x`, naux-fastest over `(p, a)`, with a carried by `u` (`v × n`):
/// `Σ_a x[K, p, a] u[a, b]`.
pub fn last_index(x: &[f64], u: &[f64], v: usize) -> Vec<f64> {
    par_matmul(x, (x.len() / v, v), false, u, (v, u.len() / v))
}

/// `[K, q, p]` of `[K, p, q]`.
pub fn swapped(x: &[f64], naux: usize, p: usize, q: usize) -> Vec<f64> {
    (0..p)
        .flat_map(|a| (0..q).flat_map(move |b| x[naux * (a + p * b)..][..naux].iter()))
        .copied()
        .collect()
}
