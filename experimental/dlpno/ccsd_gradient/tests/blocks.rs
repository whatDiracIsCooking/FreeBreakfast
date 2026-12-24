//! `blocks`' adjoints against four-point differences of `Source::blocks` and
//! `Source::slab` (#6202), on `common`'s seeded integral sets, slabs and
//! spaces with a metric of condition number 1e4: every kept pair with an
//! orbital, i = j and i ≠ j, and every LMO's singles space. Every list is
//! cut: a slab, a shell's PAOs and LMOs, a pair's fitting domain.
//!
//! The function is a seeded one of `Bᵀ B` and `Bᵀ j`, B every column of the five
//! blocks side by side: `½ ⟨G, Bᵀ B⟩ + ⟨g, Bᵀ j⟩`, G symmetric.
//!
//! **The bars.** In the integral sets and the orbitals it is a polynomial, of
//! degree four at most: `common::BAR`, 1e-10. In the metric it is one of
//! `V⁻¹`, and [`METRIC_BAR`], 1e-7 of the adjoint's largest element, is
//! truncation and rounding at a step of [`METRIC_STEP`], 1e-2 of the smallest
//! eigenvalue λ, along a direction of unit norm: `V⁻¹` changes by 1e-2 of
//! itself a step, the four-point error is `4 (h/λ)⁴` = 4e-8 of the derivative
//! if the whole direction lies along λ's eigenvector, and rounding is
//! `ε κ` = 2e-12 over 1e-2. M's asymmetry is rounding: [`SYMMETRY_BAR`],
//! 1e-12, `ε` by the root of the condition number that `L⁻¹` brings, and the
//! sums' length.

mod common;

use common::{Arrays, PAIR_SIZES, System, central, check, dot, max_abs, random, rng, symmetric};
use fb_core::primitives::lower_index;
use fb_dlpno_ccsd::dress::fitted_coulomb;
use fb_dlpno_ccsd::linalg::{add, eigh, matmul};
use fb_dlpno_ccsd::pno_integrals::{PairBlocks, Source, Space};
use fb_dlpno_ccsd::transform_vv::{LikePairs, PairIntegrals};
use fb_dlpno_ccsd_gradient::adjoint::BlocksAdjoint;
use fb_dlpno_ccsd_gradient::blocks::{SourceAdjoint, blocks_adjoint, slab_adjoint};
use fb_dlpno_mp2::transform::Slab;
use rand_xorshift::XorShiftRng;

const CONDITION: f64 = 1e4;
const METRIC_BAR: f64 = 1e-7;
const METRIC_STEP: f64 = 1e-2;
const SYMMETRY_BAR: f64 = 1e-12;
/// What a block left out must exceed.
const LEFT_OUT: f64 = 1e-3;

/// `U diag(λ) Uᵀ`, packed, U random orthogonal and λ log-spaced over [1/κ, 1].
fn metric(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let (_, u) = eigh(&symmetric(rng, n, 1.0), n).unwrap();
    let mut scaled = u.clone();
    for (k, column) in scaled.chunks_exact_mut(n).enumerate() {
        let lambda = CONDITION.powf(-(k as f64) / (n - 1) as f64);
        column.iter_mut().for_each(|x| *x *= lambda);
    }
    let v = matmul(&scaled, (n, n), false, &u, (n, n), true);
    let lower = (0..n).flat_map(|k| (0..=k).map(move |l| k + n * l));
    lower.map(|at| v[at]).collect()
}

/// What `Source::blocks` reads, moved an input at a time.
#[derive(Clone)]
struct Inputs {
    metric: Vec<f64>,
    slabs: Vec<Vec<f64>>,
    pao: Vec<Vec<f64>>,
    lmo: Vec<Vec<f64>>,
    q: Vec<f64>,
    /// The singles' Coulomb vector.
    x: Vec<f64>,
}

fn shells(set: &LikePairs) -> Vec<Vec<f64>> {
    set.shells.iter().map(|s| s.values.clone()).collect()
}

fn with_shells(set: &LikePairs, values: &[Vec<f64>]) -> LikePairs {
    let mut out = set.clone();
    for (shell, values) in out.shells.iter_mut().zip(values) {
        shell.values.clone_from(values);
    }
    out
}

/// One pair's set of blocks and its seeded function.
struct Case<'a> {
    system: &'a System,
    /// The lists alone are read.
    lists: &'a PairBlocks,
    space: &'a Space,
    /// Over every column of the five blocks: G, and g.
    quadratic: Vec<f64>,
    linear: Vec<f64>,
}

impl Case<'_> {
    fn new<'a>(
        rng: &mut XorShiftRng,
        system: &'a System,
        lists: &'a PairBlocks,
        space: &'a Space,
    ) -> Case<'a> {
        let columns: usize = lists.arrays().iter().map(|b| b.len() / lists.naux()).sum();
        Case {
            system,
            lists,
            space,
            quadratic: symmetric(rng, columns, 1.0),
            linear: random(rng, columns, 1.0),
        }
    }

    fn inputs(&self, metric: &[f64], x: &[f64]) -> Inputs {
        let integrals = &self.system.integrals;
        Inputs {
            metric: metric.to_vec(),
            slabs: integrals.slabs.iter().map(|s| s.values.clone()).collect(),
            pao: shells(&integrals.like.pao),
            lmo: shells(&integrals.like.lmo),
            q: self.space.q.clone(),
            x: x.to_vec(),
        }
    }

    /// `run` with the source, the space and the blocks at `at`.
    fn with<T>(&self, at: &Inputs, run: impl FnOnce(&Source<'_>, &Space, &PairBlocks) -> T) -> T {
        let integrals = &self.system.integrals;
        let moved = |(s, values): (&Slab, &Vec<f64>)| Slab {
            values: values.clone(),
            ..s.clone()
        };
        let slabs: Vec<Slab> = integrals.slabs.iter().zip(&at.slabs).map(moved).collect();
        let like = PairIntegrals {
            pao: with_shells(&integrals.like.pao, &at.pao),
            lmo: with_shells(&integrals.like.lmo, &at.lmo),
        };
        let source = Source {
            metric: &at.metric,
            slabs: &slabs,
            like: &like,
        };
        let space = Space {
            q: at.q.clone(),
            ..self.space.clone()
        };
        let PairBlocks { pair, occ, aux, .. } = self.lists;
        let blocks = source.blocks(*pair, &space, occ, aux).unwrap();
        run(&source, &space, &blocks)
    }

    /// Every column of the five blocks, and j.
    fn columns(blocks: &PairBlocks, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        (blocks.arrays().concat(), fitted_coulomb(blocks, x))
    }

    fn value(&self, at: &Inputs) -> f64 {
        self.with(at, |_, _, blocks| {
            let (b, j) = Self::columns(blocks, &at.x);
            let d = (j.len(), self.linear.len());
            let gram = matmul(&b, d, true, &b, d, false);
            let bj = matmul(&b, d, true, &j, (d.0, 1), false);
            0.5 * dot(&self.quadratic, &gram) + dot(&self.linear, &bj)
        })
    }

    /// The function's own partials: `B̄ = B G + j gᵀ`, `j̄ = B g`.
    fn partials(&self, blocks: &PairBlocks, x: &[f64]) -> BlocksAdjoint {
        let (b, j) = Self::columns(blocks, x);
        let (nk, n) = (j.len(), self.linear.len());
        let mut b_bar = matmul(&b, (nk, n), false, &self.quadratic, (n, n), false);
        let of_j = matmul(&j, (nk, 1), false, &self.linear, (n, 1), true);
        add(&mut b_bar, 1.0, &of_j);
        let mut out = BlocksAdjoint::of(blocks);
        let mut rest = b_bar.as_slice();
        for array in out.arrays_mut() {
            let (first, after) = rest.split_at(array.len());
            array.copy_from_slice(first);
            rest = after;
        }
        out.coulomb = matmul(&b, (nk, n), false, &self.linear, (n, 1), false);
        out
    }

    /// The adjoints at `at`, `leave` taken out of the blocks' first, and M's
    /// asymmetry.
    fn adjoint(
        &self,
        at: &Inputs,
        leave: impl Fn(&mut BlocksAdjoint),
    ) -> (SourceAdjoint, Vec<f64>, f64) {
        self.with(at, |source, space, blocks| {
            let mut b_bar = self.partials(blocks, &at.x);
            leave(&mut b_bar);
            let mut out = SourceAdjoint::zeros(source);
            let mut q_bar = vec![0.0; at.q.len()];
            let skew = blocks_adjoint(source, space, blocks, &at.x, &b_bar, &mut out, &mut q_bar);
            (out, q_bar, skew)
        })
    }
}

/// The error in the metric over the adjoint's largest element, along a unit
/// direction.
fn metric_error(rng: &mut XorShiftRng, case: &Case<'_>, at: &Inputs, v_bar: &[f64]) -> f64 {
    let n = case.system.integrals.aux.n_cols();
    let mut v = random(rng, at.metric.len(), 1.0);
    let diagonal: f64 = (0..n).map(|k| v[lower_index(k, k)].powi(2)).sum();
    let norm = (2.0 * dot(&v, &v) - diagonal).sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    let difference = central(METRIC_STEP / CONDITION, |h| {
        let mut moved = at.clone();
        add(&mut moved.metric, h, &v);
        case.value(&moved)
    });
    (difference - dot(v_bar, &v)).abs() / max_abs(v_bar)
}

#[test]
fn every_input_of_a_pairs_blocks() {
    let system = System::new(6202);
    let equations = &system.equations;
    let rng = &mut rng(62020);
    let naux = system.integrals.aux.n_cols();
    let metric = metric(rng, naux);
    let bases = &equations.bases;
    let pairs = (0..PAIR_SIZES.len()).filter(|&p| PAIR_SIZES[p] > 0);
    let sets = pairs
        .map(|p| (format!("pair {p}"), &equations.pairs[p].0, &bases.pair[p]))
        .chain((0..bases.n_lmo).map(|i| {
            (
                format!("LMO {i}"),
                &equations.singles[i].0,
                &bases.single[i],
            )
        }));
    let (mut kinds, mut cut) = ([false; 2], [false; 3]);
    let mut worst = [0.0_f64; 6];
    let mut least = f64::INFINITY;
    for (label, lists, space) in sets {
        let [i, j] = lists.pair;
        kinds[usize::from(i == j)] = true;
        // An integral outside each map is met: (k μ̃|K), (μ̃ ν̃|K), (k l|K).
        let like = &system.integrals.like;
        let misses =
            |list: &[usize], of: &[usize]| of.iter().any(|x| list.binary_search(x).is_err());
        let slabs = lists.occ.iter().map(|&k| &system.integrals.slabs[k]);
        cut[0] |= slabs.clone().any(|s| misses(&s.aux, &lists.aux))
            && slabs.clone().any(|s| misses(&s.paos, &space.paos));
        cut[1] |= lists
            .aux
            .iter()
            .any(|&k| misses(like.pao.members(k), &space.paos));
        cut[2] |= lists
            .aux
            .iter()
            .any(|&k| misses(like.lmo.members(k), &lists.occ));

        let case = Case::new(rng, &system, lists, space);
        let at = case.inputs(&metric, &random(rng, naux, 0.5));
        let (out, q_bar, skew) = case.adjoint(&at, |_| ());
        worst[5] = worst[5].max(skew);
        assert!(skew <= SYMMETRY_BAR, "{label}: M's asymmetry {skew:e}");

        let errors = [
            {
                let v = common::randomized(rng, &at.slabs, 1.0);
                let label = format!("{label}, (iμ̃|K)");
                check(&label, &at.slabs, &v, &out.fit.slabs, |x| {
                    let slabs = x.clone();
                    case.value(&Inputs {
                        slabs,
                        ..at.clone()
                    })
                })
            },
            {
                let v = common::randomized(rng, &at.pao, 1.0);
                let label = format!("{label}, (μ̃ν̃|K)");
                check(&label, &at.pao, &v, &shells(&out.like.pao), |x| {
                    let pao = x.clone();
                    case.value(&Inputs { pao, ..at.clone() })
                })
            },
            {
                let v = common::randomized(rng, &at.lmo, 1.0);
                let label = format!("{label}, (ij|K)");
                check(&label, &at.lmo, &v, &shells(&out.like.lmo), |x| {
                    let lmo = x.clone();
                    case.value(&Inputs { lmo, ..at.clone() })
                })
            },
            {
                let v = common::randomized(rng, &at.q, 1.0);
                check(&format!("{label}, Q"), &at.q, &v, &q_bar, |x| {
                    let q = x.clone();
                    case.value(&Inputs { q, ..at.clone() })
                })
            },
            metric_error(rng, &case, &at, &out.fit.metric),
        ];
        assert!(errors[4] <= METRIC_BAR, "{label}, metric: {:e}", errors[4]);
        for (worst, error) in worst.iter_mut().zip(errors) {
            *worst = worst.max(error);
        }

        // Each of the five blocks' adjoints, and j's, left out in turn.
        for left_out in 0..6 {
            let (_, _, skew) = case.adjoint(&at, |b| match left_out {
                5 => b.coulomb.fill(0.0),
                of => b.arrays_mut()[of].fill(0.0),
            });
            assert!(skew > LEFT_OUT, "{label}, {left_out} left out: {skew:e}");
            least = least.min(skew);
        }
    }
    assert_eq!(kinds, [true; 2], "i ≠ j and i = j");
    assert_eq!(cut, [true; 3], "each map leaves an integral out");
    let [slabs, pao, lmo, q, metric, skew] = worst;
    println!(
        "all: (iμ̃|K) {slabs:.1e}, (μ̃ν̃|K) {pao:.1e}, (ij|K) {lmo:.1e}, Q {q:.1e}, \
         metric {metric:.1e}, asymmetry {skew:.1e}, a block left out {least:.1e}"
    );
}

/// An LMO's slab in a space, unfitted: what `singles_slabs` gives, and any
/// other LMO in any other space.
#[test]
fn an_lmos_slab_in_a_space() {
    let system = System::new(62021);
    let rng = &mut rng(62022);
    let (integrals, bases) = (&system.integrals, &system.equations.bases);
    let mut worst = [0.0_f64; 2];
    for i in 0..bases.n_lmo {
        for space in &bases.single {
            let source = integrals.source();
            let (_, values) = source.slab(i, space);
            let w = common::randomized(rng, &values, 1.0);
            let slab = &integrals.slabs[i].values;
            let (mut slab_bar, mut q_bar) = (vec![0.0; slab.len()], vec![0.0; space.q.len()]);
            slab_adjoint(&source, i, space, &w, &mut slab_bar, &mut q_bar);
            let v = common::randomized(rng, slab, 1.0);
            let of_slab = check("slab, (iμ̃|K)", slab, &v, &slab_bar, |x| {
                let mut moved = integrals.clone();
                moved.slabs[i].values.clone_from(x);
                dot(&w, &moved.source().slab(i, space).1)
            });
            let v = common::randomized(rng, &space.q, 1.0);
            let of_q = check("slab, Q", &space.q, &v, &q_bar, |q| {
                let q = q.clone();
                dot(&w, &source.slab(i, &Space { q, ..space.clone() }).1)
            });
            worst = [worst[0].max(of_slab), worst[1].max(of_q)];

            // A second call adds.
            let once = q_bar.clone();
            slab_adjoint(&source, i, space, &w, &mut slab_bar, &mut q_bar);
            assert!(q_bar.iter().zip(&once).all(|(x, y)| *x == 2.0 * y));
        }
    }
    println!("all: slab, (iμ̃|K) {:.1e}, Q {:.1e}", worst[0], worst[1]);
}

/// What is there already is added to, and a space with no orbital gives the
/// LMOs' set and the metric their share and no panic.
#[test]
fn the_adjoints_accumulate() {
    let system = System::new(62023);
    let rng = &mut rng(62024);
    let naux = system.integrals.aux.n_cols();
    let empty = PAIR_SIZES.iter().position(|&n| n == 0).unwrap();
    for p in [1, empty] {
        let (lists, space) = (
            &system.equations.pairs[p].0,
            &system.equations.bases.pair[p],
        );
        let case = Case::new(rng, &system, lists, space);
        let at = case.inputs(&system.integrals.metric, &random(rng, naux, 0.5));
        let (once, once_q, _) = case.adjoint(&at, |_| ());
        assert!(max_abs(&once.fit.metric) > 0.0 && max_abs(&shells(&once.like.lmo).concat()) > 0.0);
        case.with(&at, |source, space, blocks| {
            let b_bar = case.partials(blocks, &at.x);
            let (mut twice, mut q_bar) = (once.clone(), once_q.clone());
            let _ = blocks_adjoint(source, space, blocks, &at.x, &b_bar, &mut twice, &mut q_bar);
            let flat = |x: &SourceAdjoint, q: &[f64]| {
                let sets = [x.fit.slabs.concat(), shells(&x.like.pao).concat()];
                [
                    sets.concat(),
                    shells(&x.like.lmo).concat(),
                    x.fit.metric.clone(),
                    q.to_vec(),
                ]
                .concat()
            };
            let (twice, once) = (flat(&twice, &q_bar), flat(&once, &once_q));
            let size = max_abs(&once);
            assert!(
                twice
                    .iter()
                    .zip(&once)
                    .all(|(x, y)| (x - 2.0 * y).abs() <= 1e-14 * size)
            );
        });
    }
}
