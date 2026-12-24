//! The amplitude equations opened to a caller (#6197): built at given
//! spaces, solved to given tolerances, their state returned.
//!
//! - **[`Equations::from_spaces`]** in [`Equations::new`]'s own spaces is the
//!   same equations: the residual at seeded random amplitudes, and every pair
//!   energy, to the bit, with strong pairs alone and with weak ones.
//! - **No molecule**: over a seeded synthetic system, with a pair missing, a
//!   weak pair of no orbital and integrals outside the maps, turning every
//!   space by its own random rotation turns the residual with it and leaves
//!   the pair energies. That is an identity of the equations, whatever the
//!   integrals; the bar is `common::TERM_BAR`, rounding of O(1) sums. It
//!   holds what carries one space into another, not the terms' coefficients:
//!   those are the oracle's, in each term's own test.
//! - **[`converge`]** returns what [`correlate`] summed, and [`Solver`]'s
//!   three controls each decide where the iteration ends.

mod common;

use common::{TERM_BAR, orthogonal, random, relative, rng};
use fb_core::primitives::lower_index;
use fb_dlpno_ccsd::energy::{Amplitudes, Equations, Solver, Spaces, converge, correlate};
use fb_dlpno_ccsd::linalg::{matmul, transposed};
use fb_dlpno_ccsd::pairs::classify;
use fb_dlpno_ccsd::pno_integrals::{Source, Space};
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd::transform_vv::{LikePairs, PairIntegrals, ShellBlock, transform_vv};
use fb_dlpno_mp2::pao::Paos;
use fb_dlpno_mp2::sparse_map::SparseMap;
use fb_dlpno_mp2::transform::Slab;
use fb_dlpno_mp2::{energy, molecules};
use rand_xorshift::XorShiftRng;

/// Random amplitudes of `equations`' shape, elements up to 0.05, a diagonal
/// pair's symmetric.
fn amplitudes(rng: &mut XorShiftRng, equations: &Equations) -> Amplitudes {
    let bases = &equations.bases;
    let single = bases.single.iter().map(|s| random(rng, s.len(), 0.05));
    let t1 = single.collect();
    let pairs = bases.pairs.iter().zip(&bases.pair);
    let t2 = pairs
        .map(|(&[i, j], s)| {
            let n = s.len();
            let mut t = random(rng, n * n, 0.05);
            if i == j {
                let other = transposed(&t, (n, n));
                t.iter_mut()
                    .zip(other)
                    .for_each(|(t, x)| *t = 0.5 * (*t + x));
            }
            t
        })
        .collect();
    Amplitudes { t1, t2 }
}

fn bits(x: &[Vec<f64>]) -> Vec<Vec<u64>> {
    let of = |x: &Vec<f64>| x.iter().map(|x| x.to_bits()).collect();
    x.iter().map(of).collect()
}

#[test]
fn from_spaces_in_news_spaces_is_new() {
    let orbitals = energy::orbitals(&molecules::load("h2o_dimer").unwrap()).unwrap();
    for (t_cut_pairs, weak) in [(1e-4, 9), (1e-3, 7)] {
        let thresholds = CcsdThresholds::with_pairs(t_cut_pairs);
        let pairs = classify(&orbitals, &thresholds).unwrap();
        assert_eq!(pairs.strong.iter().filter(|&&s| !s).count(), weak);
        let like = transform_vv(&orbitals, &pairs.domains);
        let new = Equations::new(&orbitals, &pairs, &like, &thresholds).unwrap();
        let given = Equations::from_spaces(
            &Source {
                metric: &orbitals.metric,
                slabs: &pairs.transformed.slabs,
                like: &like,
            },
            &orbitals.paos,
            &orbitals.lmos.fock,
            Spaces {
                pairs: new.bases.pairs.clone(),
                strong: new.strong.clone(),
                aux: &pairs.domains.pair_aux,
                pair: new.bases.pair.clone(),
                single: new.bases.single.clone(),
            },
            thresholds.mp2.f_cut,
        )
        .unwrap();
        assert_eq!(given.naux, orbitals.aux_atoms.len());
        assert_eq!(given.fock_diagonal, orbitals.fock_diagonal);
        for seed in 0..3 {
            let t = amplitudes(&mut rng(seed), &new);
            let (a, b) = (new.residual(&t), given.residual(&t));
            assert_eq!(bits(&a.t1), bits(&b.t1), "seed {seed}");
            assert_eq!(bits(&a.t2), bits(&b.t2), "seed {seed}");
            for p in 0..new.strong.len() {
                let of = |e: &Equations| e.pair_energy(p, &t).to_bits();
                assert_eq!(of(&new), of(&given), "seed {seed}, pair {p}");
            }
        }
    }
}

/// The plain data [`Equations::from_spaces`] takes, of no molecule.
struct Synthetic {
    paos: Paos,
    fock: Vec<f64>,
    metric: Vec<f64>,
    slabs: Vec<Slab>,
    like: PairIntegrals,
    pairs: Vec<[usize; 2]>,
    strong: Vec<bool>,
    aux: SparseMap,
    /// Per pair, then per LMO: the PAOs and orbitals of its space.
    spaces: Vec<(Vec<usize>, Vec<f64>)>,
}

const LMOS: usize = 4;
const PAOS: usize = 9;
const AUX: usize = 12;

fn symmetric(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let x = random(rng, n * n, 1.0);
    let t = transposed(&x, (n, n));
    x.iter().zip(t).map(|(x, y)| 0.5 * (x + y)).collect()
}

/// Every function of `n` but one, which depends on `skip`.
fn all_but(n: usize, skip: usize) -> Vec<usize> {
    (0..n).filter(|x| *x != skip % n).collect()
}

/// Two functions an aux shell, the shell's list `members(shell)`.
fn like(rng: &mut XorShiftRng, members: impl Fn(usize) -> Vec<usize>) -> LikePairs {
    let shells = (0..AUX / 2).map(|s| {
        let members = members(s);
        let values = random(rng, 2 * lower_index(members.len(), 0), 1.0);
        let k0 = 2 * s;
        ShellBlock {
            members,
            k0,
            values,
        }
    });
    LikePairs {
        shells: shells.collect(),
        shell_of: (0..AUX).map(|k| k / 2).collect(),
    }
}

impl Synthetic {
    fn new(seed: u64) -> Synthetic {
        let rng = &mut rng(seed);
        // (0, 3) is missing, and (1, 2) weak with no orbital.
        let pairs: Vec<[usize; 2]> = (0..LMOS)
            .flat_map(|i| (i..LMOS).map(move |j| [i, j]))
            .filter(|p| *p != [0, 3])
            .collect();
        let strong: Vec<bool> = pairs.iter().map(|p| *p != [1, 2]).collect();
        let spaces = (0..pairs.len() + LMOS)
            .map(|at| {
                let list = all_but(PAOS, 2 * at);
                let n = if at < pairs.len() && !strong[at] {
                    0
                } else {
                    2 + at % 5
                };
                let q = random(rng, list.len() * n, 0.5);
                (list, q)
            })
            .collect();
        let a = random(rng, AUX * AUX, 1.0);
        let gram = matmul(&a, (AUX, AUX), true, &a, (AUX, AUX), false);
        let metric = (0..AUX)
            .flat_map(|k| (0..=k).map(move |l| (k, l)))
            .map(|(k, l)| gram[k + AUX * l] + if k == l { 1.0 } else { 0.0 })
            .collect();
        let slabs = (0..LMOS)
            .map(|i| {
                let (paos, aux) = (all_but(PAOS, i), all_but(AUX, 3 * i));
                let values = random(rng, paos.len() * aux.len(), 1.0);
                Slab { paos, aux, values }
            })
            .collect();
        let fit: Vec<_> = (0..pairs.len()).map(|p| all_but(AUX, p)).collect();
        Synthetic {
            paos: Paos {
                nao: PAOS,
                coefficients: Vec::new(),
                overlap: symmetric(rng, PAOS),
                fock: symmetric(rng, PAOS),
                atoms: vec![0; PAOS],
            },
            fock: symmetric(rng, LMOS),
            metric,
            slabs,
            like: PairIntegrals {
                pao: like(rng, |s| all_but(PAOS, s)),
                lmo: like(rng, |s| all_but(LMOS, s)),
            },
            aux: SparseMap::from_lists(AUX, &fit),
            pairs,
            strong,
            spaces,
        }
    }

    /// The equations with the orbitals of space s turned by `turns[s]`.
    fn equations(&self, turns: &[Vec<f64>]) -> Equations {
        let mut spaces: Vec<Space> = self
            .spaces
            .iter()
            .zip(turns)
            .map(|((list, q), u)| {
                let n = q.len() / list.len();
                let q = matmul(q, (list.len(), n), false, u, (n, n), false);
                Space::new(&self.paos, list.clone(), q)
            })
            .collect();
        let single = spaces.split_off(self.pairs.len());
        Equations::from_spaces(
            &Source {
                metric: &self.metric,
                slabs: &self.slabs,
                like: &self.like,
            },
            &self.paos,
            &self.fock,
            Spaces {
                pairs: self.pairs.clone(),
                strong: self.strong.clone(),
                aux: &self.aux,
                pair: spaces,
                single,
            },
            0.0,
        )
        .unwrap()
    }
}

/// `t` in the turned orbitals: `Uᵀ t` and `Uᵀ t U`.
fn turned(t: &Amplitudes, turns: &[Vec<f64>]) -> Amplitudes {
    let (pair, single) = turns.split_at(t.t2.len());
    let t1 = t.t1.iter().zip(single).map(|(t, u)| {
        let n = t.len();
        matmul(u, (n, n), true, t, (n, 1), false)
    });
    let t2 = t.t2.iter().zip(pair).map(|(t, u)| {
        if t.is_empty() {
            return Vec::new();
        }
        common::in_space(u, t, t.len().isqrt())
    });
    Amplitudes {
        t1: t1.collect(),
        t2: t2.collect(),
    }
}

#[test]
fn the_equations_of_no_molecule_turn_with_their_spaces() {
    let (mut worst, mut worst_energy) = (0.0_f64, 0.0_f64);
    for seed in 0..4 {
        let system = Synthetic::new(seed);
        let rng = &mut rng(100 + seed);
        let sizes = system.spaces.iter().map(|(list, q)| q.len() / list.len());
        let (one, turns): (Vec<_>, Vec<_>) = sizes
            .map(|n| match n {
                0 => (Vec::new(), Vec::new()),
                _ => (common::diagonal(&vec![1.0; n]), orthogonal(rng, n)),
            })
            .unzip();
        let (plain, other) = (system.equations(&one), system.equations(&turns));
        let t = amplitudes(rng, &plain);
        let t_other = turned(&t, &turns);
        let want = turned(&plain.residual(&t), &turns);
        let got = other.residual(&t_other);
        let blocks = |r: Amplitudes| r.t1.into_iter().chain(r.t2).collect::<Vec<_>>();
        for (got, want) in blocks(got).iter().zip(&blocks(want)) {
            if !want.is_empty() {
                worst = worst.max(relative(got, want));
            }
        }
        for p in 0..plain.strong.len() {
            let (a, b) = (plain.pair_energy(p, &t), other.pair_energy(p, &t_other));
            assert_eq!(a == 0.0, !plain.strong[p], "pair {p}");
            worst_energy = worst_energy.max((a - b).abs());
        }
    }
    println!("residual {worst:.2e} relative, energies {worst_energy:.2e}, bar {TERM_BAR:e}");
    assert!(worst <= TERM_BAR && worst_energy <= TERM_BAR);
}

#[test]
fn converge_returns_the_state_of_the_energy() {
    let orbitals = energy::orbitals(&molecules::load("h2o_dimer").unwrap()).unwrap();
    let thresholds = CcsdThresholds::default();
    let state = converge(&orbitals, &thresholds).unwrap();
    let alone = correlate(&orbitals, &thresholds).unwrap();
    assert_eq!(state.energy.pairs, alone.pairs);
    assert_eq!(
        state.energy.correlation().to_bits(),
        alone.correlation().to_bits()
    );

    let equations = &state.equations;
    let default = Solver::default();
    let norm = |t: &Amplitudes| {
        let r = equations.residual(t);
        let all: Vec<f64> = r.t1.iter().chain(&r.t2).flatten().copied().collect();
        common::norm(&all)
    };
    let loose = norm(&state.amplitudes);
    assert!(loose <= default.residual, "{loose:e}");
    let e = equations.energy(&state.amplitudes);
    assert!((e - state.energy.e_strong).abs() < 1e-14);

    // Each control decides: a tighter residual goes on past the default's
    // point, a tighter energy alone too, and too few updates are an error.
    let tight = Solver {
        residual: 1e-12,
        ..default
    };
    let solution = equations.solve(state.amplitudes.clone(), &tight).unwrap();
    let reached = norm(&solution.amplitudes);
    println!(
        "residual {loose:.1e}, then {reached:.1e} after {} more updates",
        solution.iterations
    );
    assert!(reached <= tight.residual && solution.iterations > 1);
    let any = Solver {
        residual: f64::INFINITY,
        energy: f64::INFINITY,
        max_iterations: 60,
    };
    let start = || state.amplitudes.clone();
    assert_eq!(equations.solve(start(), &any).unwrap().iterations, 0);
    let still = Solver { energy: 0.0, ..any };
    assert!(equations.solve(start(), &still).unwrap().iterations > 1);
    let short = Solver {
        max_iterations: 2,
        ..tight
    };
    assert!(equations.solve(start(), &short).is_err());
}
