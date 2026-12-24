//! What the checks of the residual's terms share (#6201): a seeded
//! synthetic system, no molecule, and the exact stencil every adjoint is
//! held against. A test file says `mod common;` and uses its own part.
//!
//! **The system.** [`System::new`] is four LMOs with one pair missing, two
//! weak pairs, one of them with no orbital, and spaces of 0 to 6 orbitals
//! over random PAOs with a random symmetric `S̃` and `F̃`. Its `equations` are
//! the forward's own, `Equations::from_spaces` of a random `Source`; beside
//! them is every intermediate a term reads, each block **an independent
//! random array** and not made from the ones before it, so that each term is
//! checked alone and in inputs the forward would tie together (`oo` and `eo`,
//! a diagonal pair's two ends). The doubles of a diagonal pair are symmetric,
//! in the point and in every direction ([`System::doubles`]): only the
//! symmetric part of its adjoint has a meaning.
//!
//! **The check.** [`check`] takes one kind of input, a direction in it, the
//! adjoint, and the scalar function of it; it moves each array of the input
//! alone and holds `⟨x̄, v⟩` against [`central`]'s difference at [`STEP`]. What
//! an input is made of is its [`Arrays`]: implemented here for the forward's
//! containers and the adjoints', which list the same arrays in the same
//! order. The overlaps and the spaces' Fock blocks travel as a
//! [`SpacesAdjoint`] of **values**, one array an overlap ([`overlaps`],
//! [`with_overlaps`]). So, for a term R of the doubles `t2` and the overlaps,
//! `w` a seeded weight, `bar` and `out` the adjoints from `w`:
//!
//! ```ignore
//! let v = system.doubles(&mut rng, 1.0);
//! check("t2", &t2, &v, &bar.t2, |t2| dot(&w, &term(bases, p, t2)));
//! let (x, v) = (overlaps(eq), system.overlap_direction(&mut rng));
//! check("S", &x, &v, &out, |x| {
//!     dot(&w, &term(&with_overlaps(eq, x).bases, p, &t2))
//! });
//! ```
//!
//! **What [`BAR`] means.** Along one array each function is a polynomial of
//! degree at most four, for which the four-point stencil has no truncation
//! at any step. What is left is rounding over the step: a value summed from
//! N products rounds by at most `N u` of their size, `u = 1.1e-16`, N the
//! longest chain of sums, under 1e3 at these sizes, and the stencil divides
//! by `STEP = 1/8`: 1e-12 of the function's size, and 1e-10 leaves the
//! derivative a hundredth of that size. The error is over `Σ |x̄ v|`, the size
//! of the terms the derivative is summed from. An array the function does not
//! read has a zero adjoint and a zero difference, exactly.
//!
//! A check that is not polynomial (a division, an eigenbasis) calls
//! [`central`] with its own step.

#![allow(dead_code)] // Each test file uses its own part.

use fb_core::primitives::lower_index;
use fb_dlpno_ccsd::dress::FockBlocks;
use fb_dlpno_ccsd::energy::{Amplitudes, Equations, Spaces};
use fb_dlpno_ccsd::linalg::{add, matmul, transposed};
use fb_dlpno_ccsd::pno_integrals::{PairBlocks, Source, Space};
use fb_dlpno_ccsd::r2_fock::FockParts;
use fb_dlpno_ccsd::r2_ring::RingParts;
use fb_dlpno_ccsd::transform_vv::{LikePairs, PairIntegrals, ShellBlock};
use fb_dlpno_ccsd_gradient::adjoint::{
    AmplitudesAdjoint, BlocksAdjoint, FockAdjoint, SpacesAdjoint,
};
use fb_dlpno_mp2::pao::Paos;
use fb_dlpno_mp2::sparse_map::SparseMap;
use fb_dlpno_mp2::transform::Slab;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// The relative error allowed of a function polynomial of degree four.
pub const BAR: f64 = 1e-10;

/// [`check`]'s step, a power of two: a move is exact but for the sum's own
/// rounding.
pub const STEP: f64 = 0.125;

/// The kept pairs: 03 is missing.
pub const PAIRS: [[usize; 2]; 9] = [
    [0, 0],
    [0, 1],
    [0, 2],
    [1, 1],
    [1, 2],
    [1, 3],
    [2, 2],
    [2, 3],
    [3, 3],
];

/// Which of [`PAIRS`] are strong: 02 and 13 are weak.
pub const STRONG: [bool; 9] = [true, true, false, true, true, false, true, true, true];

/// The orbitals of each of [`PAIRS`]' spaces: the weak pair 13 has none.
pub const PAIR_SIZES: [usize; 9] = [5, 4, 2, 3, 6, 0, 5, 3, 1];

/// The orbitals of each LMO's singles space.
pub const SINGLE_SIZES: [usize; 4] = [6, 4, 5, 2];

const N_LMO: usize = 4;
const NAO: usize = 12;
/// The PAOs of a domain.
const DOMAIN: usize = 8;
/// The aux shells, of three functions each, and the functions a pair is
/// fitted over.
const SHELLS: usize = 4;
const FITTED: usize = 9;

pub fn rng(seed: u64) -> XorShiftRng {
    XorShiftRng::seed_from_u64(seed)
}

pub fn random(rng: &mut XorShiftRng, len: usize, scale: f64) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-scale..scale)).collect()
}

/// A random symmetric `n × n` matrix.
pub fn symmetric(rng: &mut XorShiftRng, n: usize, scale: f64) -> Vec<f64> {
    let x = random(rng, n * n, scale);
    let mut out = transposed(&x, (n, n));
    add(&mut out, 1.0, &x);
    out.iter_mut().for_each(|x| *x *= 0.5);
    out
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn max_abs(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, x| f64::max(m, x.abs()))
}

/// The arrays an input or its adjoint is made of, in one order for both.
pub trait Arrays {
    fn arrays(&self) -> Vec<&[f64]>;
    fn arrays_mut(&mut self) -> Vec<&mut [f64]>;
}

impl Arrays for Vec<f64> {
    fn arrays(&self) -> Vec<&[f64]> {
        vec![self]
    }
    fn arrays_mut(&mut self) -> Vec<&mut [f64]> {
        vec![self]
    }
}

/// Element by element: every pair's doubles, parts, blocks.
impl<T: Arrays> Arrays for Vec<T> {
    fn arrays(&self) -> Vec<&[f64]> {
        self.iter().flat_map(T::arrays).collect()
    }
    fn arrays_mut(&mut self) -> Vec<&mut [f64]> {
        self.iter_mut().flat_map(T::arrays_mut).collect()
    }
}

/// [`Arrays`] of a struct by its named fields, each an [`Arrays`].
macro_rules! arrays {
    ($type:ty: $($field:ident),+) => {
        impl Arrays for $type {
            fn arrays(&self) -> Vec<&[f64]> {
                [$(self.$field.arrays()),+].concat()
            }
            fn arrays_mut(&mut self) -> Vec<&mut [f64]> {
                let mut out = Vec::new();
                $(out.extend(self.$field.arrays_mut());)+
                out
            }
        }
    };
}

// The metric's factor is no input of a term.
arrays!(PairBlocks: ov, oo, eo, vv, vo);
// `coulomb` has no array beside it in `PairBlocks`: check it as a `Vec`.
arrays!(BlocksAdjoint: ov, oo, eo, vv, vo);
arrays!(FockBlocks: oo, ov, vv, vo);
arrays!(FockAdjoint: oo, ov, vv, vo);
arrays!(Amplitudes: t1, t2);
arrays!(AmplitudesAdjoint: t1, t2);
arrays!(FockParts: driving, f_vv, f_oo, w, particle, hole);

impl Arrays for RingParts {
    fn arrays(&self) -> Vec<&[f64]> {
        vec![&self.exchange, &self.d[0], &self.d[1]]
    }
    fn arrays_mut(&mut self) -> Vec<&mut [f64]> {
        let [first, second] = &mut self.d;
        vec![&mut self.exchange, first, second]
    }
}

/// Every overlap, then every space's Fock block.
impl Arrays for SpacesAdjoint {
    fn arrays(&self) -> Vec<&[f64]> {
        let maps = [&self.pair_pair, &self.single_pair, &self.single_single];
        let overlaps = maps.into_iter().flat_map(|m| m.values());
        let focks = self.pair_fock.iter().chain(&self.single_fock);
        overlaps.chain(focks).map(Vec::as_slice).collect()
    }
    fn arrays_mut(&mut self) -> Vec<&mut [f64]> {
        let maps = [
            &mut self.pair_pair,
            &mut self.single_pair,
            &mut self.single_single,
        ];
        let overlaps = maps.into_iter().flat_map(|m| m.values_mut());
        let focks = self.pair_fock.iter_mut().chain(&mut self.single_fock);
        overlaps.chain(focks).map(Vec::as_mut_slice).collect()
    }
}

/// `x`'s shape with every element random, below `scale`: a direction, a
/// weight, or an independent input. Symmetric nowhere.
pub fn randomized<X: Arrays + Clone>(rng: &mut XorShiftRng, x: &X, scale: f64) -> X {
    let mut out = x.clone();
    for array in out.arrays_mut() {
        array.fill_with(|| rng.random_range(-scale..scale));
    }
    out
}

/// The four-point central difference of `value` at 0 in steps of `h`, exact
/// but for rounding for a polynomial of degree four.
pub fn central(h: f64, value: impl Fn(f64) -> f64) -> f64 {
    let odd = |h: f64| value(h) - value(-h);
    (8.0 * odd(h) - odd(2.0 * h)) / (12.0 * h)
}

/// `⟨x̄, v⟩` against [`central`]'s difference of `value` along `v`, each
/// array of `x` moved alone, within [`BAR`] of `Σ |x̄ v|`. The largest error
/// is printed and returned.
///
/// # Panics
///
/// At an error above [`BAR`], arrays that do not line up, or an adjoint
/// zero in every array, which would check nothing.
pub fn check<X: Arrays + Clone>(
    label: &str,
    x: &X,
    v: &X,
    x_bar: &impl Arrays,
    value: impl Fn(&X) -> f64,
) -> f64 {
    let (x_bar, v) = (x_bar.arrays(), v.arrays());
    let count = x.arrays().len();
    assert_eq!([x_bar.len(), v.len()], [count; 2], "{label}: the arrays");
    let mut worst = 0.0_f64;
    for (at, (x_bar, v)) in x_bar.iter().zip(&v).enumerate() {
        let analytic = dot(x_bar, v);
        let along = central(STEP, |h| {
            let mut moved = x.clone();
            add(moved.arrays_mut()[at], h, v);
            value(&moved)
        });
        let scale: f64 = x_bar.iter().zip(*v).map(|(x, v)| (x * v).abs()).sum();
        let error = match (analytic - along).abs() {
            0.0 => 0.0,
            difference => difference / scale,
        };
        assert!(
            error <= BAR,
            "{label}, array {at} of {count}: {analytic:e} against {along:e}, off by {error:e}"
        );
        worst = worst.max(error);
    }
    assert!(
        x_bar.iter().any(|x| max_abs(x) > 0.0),
        "{label}: the adjoint is zero"
    );
    println!("{label}: worst {worst:.1e} over {count} arrays");
    worst
}

/// The integrals behind [`System`]'s equations, `Source`'s arrays owned.
#[derive(Clone)]
pub struct Integrals {
    /// `(K|L)`, packed.
    pub metric: Vec<f64>,
    pub slabs: Vec<Slab>,
    pub like: PairIntegrals,
    /// Pair to its fitting domain.
    pub aux: SparseMap,
    /// `F_ij`, `n_lmo²`: about −1.2 on the diagonal, below every space's
    /// Fock block.
    pub lmo_fock: Vec<f64>,
}

/// One seeded synthetic molecule; this file's head says what is tied to what.
#[derive(Clone)]
pub struct System {
    /// `overlap` and `fock` alone are filled. `S̃` is near 1 and `F̃` positive
    /// definite.
    pub paos: Paos,
    pub integrals: Integrals,
    /// Of `integrals` in the spaces, `f_cut` 0.
    pub equations: Equations,
    /// Every pair's doubles, weak ones too, and the singles.
    pub amplitudes: Amplitudes,
    /// Per pair, a dressed set.
    pub dressed: Vec<(PairBlocks, FockBlocks)>,
    /// Per LMO i, the second dressed set, in i's singles space.
    pub dressed_singles: Vec<(PairBlocks, FockBlocks)>,
    /// Per pair, what `r2_fock::parts` gives.
    pub fock_parts: Vec<FockParts>,
    /// What `r2_fock::hole_fock` gives, `n_lmo × n_lmo`.
    pub hole_fock: Vec<f64>,
    /// Per pair, what `r2_ring::parts` gives.
    pub ring_parts: Vec<RingParts>,
    /// Per pair, what `r1::parts` gives.
    pub singles_parts: Vec<Vec<f64>>,
}

impl System {
    pub fn new(seed: u64) -> System {
        let rng = &mut rng(seed);
        let paos = Paos {
            nao: NAO,
            coefficients: Vec::new(),
            overlap: shifted(symmetric(rng, NAO, 0.2), 1.0),
            fock: shifted(symmetric(rng, NAO, 0.2), 1.0),
            atoms: vec![0; NAO],
        };
        let integrals = Integrals::new(rng);
        let mut space = |n: usize| Space {
            paos: subset(rng, NAO, DOMAIN),
            q: random(rng, DOMAIN * n, 0.6),
            fock: Vec::new(),
        };
        let pair = PAIR_SIZES.map(&mut space).to_vec();
        let single = SINGLE_SIZES.map(&mut space).to_vec();
        let equations = integrals.equations(&paos, &pair, &single);

        let blocks = |rng: &mut XorShiftRng, of: &[(PairBlocks, FockBlocks)]| {
            let random = |(b, f)| (randomized(rng, b, 0.5), randomized(rng, f, 0.5));
            of.iter().map(|(b, f)| (b, f)).map(random).collect()
        };
        let dressed: Vec<(PairBlocks, FockBlocks)> = blocks(rng, &equations.pairs);
        let dressed_singles = blocks(rng, &equations.singles);
        let t1 = SINGLE_SIZES.map(|n| random(rng, n, 0.5)).to_vec();
        let t2 = doubles(rng, 0.5);
        let sizes = |p: usize| (PAIR_SIZES[p], equations.bases.occ[p].len());
        let fock_parts = (0..PAIRS.len())
            .map(|p| {
                let (n, no) = sizes(p);
                let mut of = |len| random(rng, len, 0.5);
                FockParts {
                    driving: of(n * n),
                    f_vv: of(n * n),
                    f_oo: of(2 * no),
                    w: of(no * no),
                    particle: of(n * n),
                    hole: of(2 * no),
                }
            })
            .collect();
        let hole_fock = random(rng, N_LMO * N_LMO, 0.5);
        let ring_parts = PAIR_SIZES
            .map(|n| RingParts {
                exchange: random(rng, n * n, 0.5),
                d: [random(rng, n * n, 0.5), random(rng, n * n, 0.5)],
            })
            .to_vec();
        let singles_parts = (0..PAIRS.len())
            .map(|p| random(rng, sizes(p).0 * sizes(p).1, 0.5))
            .collect();
        System {
            paos,
            integrals,
            equations,
            amplitudes: Amplitudes { t1, t2 },
            dressed,
            dressed_singles,
            fock_parts,
            hole_fock,
            ring_parts,
            singles_parts,
        }
    }

    /// Random doubles of every pair, a diagonal one's symmetric: a point, a
    /// direction, or the multipliers `Λ`, of which a term reads a strong
    /// pair's alone.
    pub fn doubles(&self, rng: &mut XorShiftRng, scale: f64) -> Vec<Vec<f64>> {
        doubles(rng, scale)
    }

    /// A random direction in every overlap and every space's Fock block, the
    /// latter symmetric.
    pub fn overlap_direction(&self, rng: &mut XorShiftRng) -> SpacesAdjoint {
        let mut v = randomized(rng, &SpacesAdjoint::zeros(&self.equations.bases), 1.0);
        for fock in v.pair_fock.iter_mut().chain(&mut v.single_fock) {
            *fock = symmetric(rng, fock.len().isqrt(), 1.0);
        }
        v
    }
}

impl Integrals {
    fn new(rng: &mut XorShiftRng) -> Integrals {
        let naux = 3 * SHELLS;
        let a = random(rng, naux * naux, 1.0);
        let gram = matmul(&a, (naux, naux), false, &a, (naux, naux), true);
        let metric = shifted(gram, 2.0);
        let metric = (0..naux)
            .flat_map(|k| (0..=k).map(move |l| k + naux * l))
            .map(|at| metric[at])
            .collect();
        let slabs = (0..N_LMO)
            .map(|_| Slab {
                paos: subset(rng, NAO, NAO - 2),
                aux: subset(rng, naux, naux - 2),
                values: random(rng, (NAO - 2) * (naux - 2), 0.5),
            })
            .collect();
        let mut like = |n: usize, listed: usize| LikePairs {
            shells: (0..SHELLS)
                .map(|s| ShellBlock {
                    members: subset(rng, n, listed),
                    k0: 3 * s,
                    values: random(rng, 3 * lower_index(listed, 0), 0.5),
                })
                .collect(),
            shell_of: (0..naux).map(|k| k / 3).collect(),
        };
        let like = PairIntegrals {
            pao: like(NAO, NAO - 1),
            lmo: like(N_LMO, N_LMO - 1),
        };
        let aux: Vec<_> = PAIRS.iter().map(|_| subset(rng, naux, FITTED)).collect();
        Integrals {
            metric,
            slabs,
            like,
            aux: SparseMap::from_lists(naux, &aux),
            lmo_fock: shifted(symmetric(rng, N_LMO, 0.2), -1.2),
        }
    }

    pub fn source(&self) -> Source<'_> {
        Source {
            metric: &self.metric,
            slabs: &self.slabs,
            like: &self.like,
        }
    }

    /// The equations over [`PAIRS`] in the spaces of these orbitals over
    /// `paos`; the spaces' Fock blocks are made here. The orbitals are not
    /// orthonormal, and nothing a term reads says so but `S^{i,i}` of a
    /// singles space with itself: that one is the identity, as it is at every
    /// geometry.
    pub fn equations(&self, paos: &Paos, pair: &[Space], single: &[Space]) -> Equations {
        let made = |s: &Space| Space::new(paos, s.paos.clone(), s.q.clone());
        let spaces = Spaces {
            pairs: PAIRS.to_vec(),
            strong: STRONG.to_vec(),
            aux: &self.aux,
            pair: pair.iter().map(made).collect(),
            single: single.iter().map(made).collect(),
        };
        let source = self.source();
        let mut out = Equations::from_spaces(&source, paos, &self.lmo_fock, spaces, 0.0).unwrap();
        for (i, between) in out.between_singles.iter_mut().enumerate() {
            let at = out.singles[i].0.ends[0];
            let n = SINGLE_SIZES[i];
            between[at] = shifted(vec![0.0; n * n], 1.0);
        }
        out
    }
}

/// The values of every overlap `equations` store and of every space's Fock
/// block, one array each.
pub fn overlaps(equations: &Equations) -> SpacesAdjoint {
    let bases = &equations.bases;
    let mut out = SpacesAdjoint::zeros(bases);
    out.pair_pair.clone_from(&bases.pair_pair);
    out.single_pair.clone_from(&bases.single_pair);
    for (&(i, k), s) in &mut out.single_single {
        let at = equations.singles[i].0.occ.binary_search(&k).unwrap();
        s.clone_from(&equations.between_singles[i][at]);
    }
    let focks = |spaces: &[Space]| spaces.iter().map(|s| s.fock.clone()).collect();
    out.pair_fock = focks(&bases.pair);
    out.single_fock = focks(&bases.single);
    out
}

/// `equations` with [`overlaps`]' arrays at `x`, everywhere each is held:
/// `S^{i,k}` in both orders, a Fock block in its space and in its pair's or
/// LMO's undressed `vv`.
pub fn with_overlaps(equations: &Equations, x: &SpacesAdjoint) -> Equations {
    let mut out = equations.clone();
    out.bases.pair_pair.clone_from(&x.pair_pair);
    out.bases.single_pair.clone_from(&x.single_pair);
    for (&(i, k), s) in &x.single_single {
        let at = |i: usize, k: usize| equations.singles[i].0.occ.binary_search(&k).unwrap();
        let dims = [i, k].map(|i| equations.bases.single[i].len());
        out.between_singles[i][at(i, k)].clone_from(s);
        out.between_singles[k][at(k, i)] = transposed(s, dims.into());
    }
    for (p, f) in x.pair_fock.iter().enumerate() {
        out.bases.pair[p].fock.clone_from(f);
        out.pairs[p].1.vv.clone_from(f);
    }
    for (i, f) in x.single_fock.iter().enumerate() {
        out.bases.single[i].fock.clone_from(f);
        out.singles[i].1.vv.clone_from(f);
    }
    out
}

/// [`System::doubles`].
fn doubles(rng: &mut XorShiftRng, scale: f64) -> Vec<Vec<f64>> {
    let of = |([i, j], n): ([usize; 2], usize)| {
        if i == j {
            symmetric(rng, n, scale)
        } else {
            random(rng, n * n, scale)
        }
    };
    PAIRS.into_iter().zip(PAIR_SIZES).map(of).collect()
}

/// The square `x` with `shift` added to its diagonal.
fn shifted(mut x: Vec<f64>, shift: f64) -> Vec<f64> {
    let n = x.len().isqrt();
    x.iter_mut().step_by(n + 1).for_each(|x| *x += shift);
    x
}

/// `count` of `0..n`, sorted.
fn subset(rng: &mut XorShiftRng, n: usize, count: usize) -> Vec<usize> {
    let mut keys: Vec<(f64, usize)> = (0..n).map(|x| (rng.random_range(0.0..1.0), x)).collect();
    keys.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<usize> = keys[..count].iter().map(|k| k.1).collect();
    out.sort_unstable();
    out
}
