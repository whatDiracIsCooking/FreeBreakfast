//! Stochastic selection by coupled blocks (#5424): at a point where no
//! coupling region is open, the basis's uncoupled groups of TBFs are found
//! and one of them is kept, with the probability of its population.
//!
//! TBFs `i` and `j` are coupled when `|H_ij − Ē S_ij| ≥ ε`, with
//! `Ē = c†Hc / c†Sc`, so that the threshold is one on the coupling and not
//! on the absolute energy ([`blocks`]); the blocks are the connected
//! components of that graph. Block `α` is kept with probability
//! `p_α = c_α† S_αα c_α / Σ_β c_β† S_ββ c_β`, one uniform draw, and its
//! amplitudes are scaled so that `c†Sc` is what it was ([`select`]); the
//! other TBFs leave the basis with their pairs' centroid histories. With one
//! block nothing is drawn.
//!
//! This is SSAIMS, the stochastic-selection AIMS of pySpawn17 and
//! openfms's energy-based selection: B. F. E. Curchod, W. J. Glover and
//! T. J. Martínez, "SSAIMS: stochastic-selection ab initio multiple
//! spawning", J. Phys. Chem. A 124, 6133 (2020). The run loop that calls it
//! is [`crate::run`].
//!
//! [`Selection::Decoherence`] (#5428) is openfms's AIMSWISS: each spawn
//! records a decoherence time `τ_D` from the parent's and the child's
//! forces at the spawn point ([`decoherence_time`]), and from
//! `t_spawn + τ_D` on the edge between that parent and child is left out of
//! the graph ([`due`]), so that the two are separated at the first point
//! where nothing else holds them together: Y. Lassmann and
//! B. F. E. Curchod, "AIMSWISS—Ab initio multiple spawning with informed
//! stochastic selections", J. Chem. Phys. 154, 211106 (2021),
//! doi:10.1063/5.0052118.

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::basis::{Basis, Matrix};
use crate::spawn::Spawn;

/// How the basis is selected ([`crate::run::Settings::selection`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Selection {
    /// By the energy-shifted coupling `|H_ij − Ē S_ij|` against `epsilon`
    /// (a.u. of energy), each draw uniform from ChaCha8 seeded by `seed` on
    /// `stream` (an ensemble's sample's index, [`crate::run::ensemble`]).
    Energy {
        epsilon: f64,
        seed: u64,
        stream: u64,
    },
    /// As [`Selection::Energy`], and from `t_spawn + τ_D` on
    /// ([`Spawn::decoherence`]) without the edge between that spawn's parent
    /// and child ([`due`]), until a selection puts the two in different blocks.
    Decoherence {
        epsilon: f64,
        seed: u64,
        stream: u64,
    },
}

impl Selection {
    /// The rule with its draws on `stream`, a sample's its index.
    pub fn on(mut self, stream: u64) -> Self {
        let (Selection::Energy { stream: of, .. } | Selection::Decoherence { stream: of, .. }) =
            &mut self;
        *of = stream;
        self
    }

    /// The generator of the run's draws, at its start.
    pub(crate) fn generator(&self) -> ChaCha8Rng {
        let (Selection::Energy { seed, stream, .. } | Selection::Decoherence { seed, stream, .. }) =
            *self;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        rng.set_stream(stream);
        rng
    }
}

/// One selection that drew: where, what it kept and dropped, and the
/// probability of what it kept.
#[derive(Clone, Debug, PartialEq)]
pub struct Selected {
    /// The time of the point.
    pub time: f64,
    /// The TBFs kept, by their index in the basis before the selection, ascending.
    pub kept: Vec<usize>,
    /// The TBFs dropped, likewise.
    pub dropped: Vec<usize>,
    /// `p_α` of the kept block.
    pub probability: f64,
    /// The due parent–child pairs ([`due`]) it put in different blocks, by
    /// their indices before the selection: the pairs that triggered it under
    /// [`Selection::Decoherence`], empty under [`Selection::Energy`].
    pub separated: Vec<(usize, usize)>,
}

/// The decoherence time `τ_D = 1 / √(Σ_k (F_k^parent − F_k^child)² / (4 α_k))`
/// of a spawn whose parent's and child's own-state forces at the spawn
/// point are `parent` and `child` (`F = −∇E`, [`crate::gaussian::Motion::force`]),
/// with widths `width`: infinite at equal forces.
///
/// # Panics
///
/// If `child` or `width` does not have one entry per coordinate of `parent`.
pub fn decoherence_time(parent: &[f64], child: &[f64], width: &[f64]) -> f64 {
    assert!(
        child.len() == parent.len() && width.len() == parent.len(),
        "one force and width per coordinate"
    );
    let rate: f64 = parent
        .iter()
        .zip(child)
        .zip(width)
        .map(|((p, c), a)| (p - c) * (p - c) / (4.0 * a))
        .sum();
    1.0 / rate.sqrt()
}

/// The parent–child pairs whose decoherence time has come at `time` under
/// `rule`, by their indices in the basis now: each of `spawns` with
/// `time ≥ Spawn::time + Spawn::decoherence` whose parent and child are
/// both still in the basis after `selections` (a selection that separates
/// the two drops one of them, which clears the pair). Empty under
/// [`Selection::Energy`].
///
/// A spawn's indices are those of the basis it joined; the selections after
/// its join map them on. None is at a join's time: a child joins inside a
/// coupling region, where nothing is selected.
pub fn due(
    rule: &Selection,
    spawns: &[Spawn],
    selections: &[Selected],
    time: f64,
) -> Vec<(usize, usize)> {
    if let Selection::Energy { .. } = rule {
        return vec![];
    }
    spawns
        .iter()
        .filter(|sp| time >= sp.time + sp.decoherence)
        .filter_map(|sp| {
            let mut pair = (sp.parent, sp.child);
            for x in selections.iter().filter(|x| x.time > sp.joined) {
                pair = (
                    x.kept.binary_search(&pair.0).ok()?,
                    x.kept.binary_search(&pair.1).ok()?,
                );
            }
            Some(pair)
        })
        .collect()
}

/// `c†Ac` over the indices `of`.
fn quadratic(a: &Matrix, c: &[Complex64], of: &[usize]) -> Complex64 {
    of.iter()
        .flat_map(|&i| of.iter().map(move |&j| c[i].conj() * a[(i, j)] * c[j]))
        .sum()
}

/// The connected components of the coupling graph of `h` and `s` at
/// amplitudes `c`: an edge where `|H_ij − Ē S_ij| ≥ epsilon`,
/// `Ē = Re(c†Hc) / c†Sc`, except between the two of each pair of `removed`.
/// Each block ascending, the blocks by their first index.
pub fn blocks(
    h: &Matrix,
    s: &Matrix,
    c: &[Complex64],
    epsilon: f64,
    removed: &[(usize, usize)],
) -> Vec<Vec<usize>> {
    let n = c.len();
    let all: Vec<usize> = (0..n).collect();
    let mean = quadratic(h, c, &all).re / quadratic(s, c, &all).re;
    let mut block = vec![usize::MAX; n];
    let mut out: Vec<Vec<usize>> = vec![];
    for root in 0..n {
        if block[root] != usize::MAX {
            continue;
        }
        let label = out.len();
        block[root] = label;
        let mut members = vec![root];
        let mut next = 0;
        while next < members.len() {
            let i = members[next];
            next += 1;
            for j in 0..n {
                if block[j] == usize::MAX
                    && !removed.contains(&(i, j))
                    && !removed.contains(&(j, i))
                    && (h[(i, j)] - mean * s[(i, j)]).norm() >= epsilon
                {
                    block[j] = label;
                    members.push(j);
                }
            }
        }
        members.sort_unstable();
        out.push(members);
    }
    out
}

/// One selection of `basis`, whose `S` and `H` at its current point are `s`
/// and `h`, at `time`, with the pairs `due` ([`due`]) out of the graph: with more than one block ([`blocks`]), one uniform
/// draw of `rng` keeps a block with its probability, its amplitudes scaled
/// by `√(c†Sc / c_α† S_αα c_α)`, and removes the other TBFs and their pairs'
/// centroid histories; the basis is assembled again at its next step (as
/// after [`Basis::add`]: a pair whose centroid history is at this point
/// makes no call there). With one block the basis and `rng` are untouched
/// and `None` is returned.
///
/// # Panics
///
/// If `h` or `s` is not of the basis's dimension.
pub fn select<C: Clone>(
    selection: &Selection,
    basis: &mut Basis<C>,
    h: &Matrix,
    s: &Matrix,
    time: f64,
    rng: &mut ChaCha8Rng,
    due: &[(usize, usize)],
) -> Option<Selected> {
    let (Selection::Energy { epsilon, .. } | Selection::Decoherence { epsilon, .. }) = *selection;
    let c = basis.amplitudes();
    assert!(
        h.dim() == c.len() && s.dim() == c.len(),
        "S and H of the basis's dimension"
    );
    let blocks = blocks(h, s, c, epsilon, due);
    if blocks.len() == 1 {
        return None;
    }
    let all: Vec<usize> = (0..c.len()).collect();
    let norm = quadratic(s, c, &all).re;
    let populations: Vec<f64> = blocks.iter().map(|b| quadratic(s, c, b).re).collect();
    let total: f64 = populations.iter().sum();
    let u = rng.random::<f64>() * total;
    let mut below = 0.0;
    let mut chosen = blocks.len() - 1;
    for (k, p) in populations.iter().enumerate() {
        below += p;
        if u < below {
            chosen = k;
            break;
        }
    }
    let kept = blocks[chosen].clone();
    let block = |i: usize| blocks.iter().position(|b| b.contains(&i));
    let separated = due
        .iter()
        .copied()
        .filter(|&(a, b)| block(a) != block(b))
        .collect();
    let dropped: Vec<usize> = all.into_iter().filter(|i| !kept.contains(i)).collect();
    let scale = (norm / populations[chosen]).sqrt();
    basis.retain(&kept, s);
    for c in &mut basis.amplitudes {
        *c *= scale;
    }
    Some(Selected {
        time,
        kept,
        dropped,
        probability: populations[chosen] / total,
        separated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    use crate::basis::{Coupling, Elements};
    use crate::electronic::{
        self, Eigenvectors, Electronic, Overlaps, Point, Signs, Surrogate, Want,
    };
    use crate::gaussian::Gaussian;
    use crate::grid::Packet;
    use crate::model::{Cone, Cut, Diabatic};
    use crate::run::{self, Settings, alone, wigner};
    use crate::spawn::{Direction, Spawning};
    use crate::trajectory::Tbf;

    /// The cone at an offset of one width: the packet of `run`'s tests.
    fn cone() -> Packet {
        Packet {
            state: 1,
            centre: vec![-4.0, std::f64::consts::FRAC_1_SQRT_2],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        }
    }

    fn settings(mode: Coupling, selection: Option<Selection>) -> Settings {
        Settings {
            mode,
            spawning: Spawning::new(Direction::Coupling),
            dt: 2.0,
            time: 600.0,
            elements: Elements::Centroid,
            substeps: 1,
            refine: None,
            selection,
            propagator: Default::default(),
            prune: None,
            flip: Default::default(),
            field: None,
            norm_step: None,
            norm_run: None,
        }
    }

    /// The selected runs' `epsilon`: 1e-3 in mode `Crude`, whose elements
    /// between states fall off more slowly, so that at 1e-4 its blocks part
    /// first at t = 646, past the readout.
    fn epsilon(mode: Coupling) -> f64 {
        if mode == Coupling::Crude { 1e-3 } else { 1e-4 }
    }

    /// The run of the cone's packet's first sample (seed 4962, its
    /// surrogate's signs from 4963) under `settings`, its evaluations
    /// counted and logged.
    fn sampled(settings: &Settings) -> (run::Outcome<Eigenvectors>, run::Evaluations, Vec<Call>) {
        let g = wigner(&mut ChaCha8Rng::seed_from_u64(4962), &cone());
        let mut s = run::Counted::new(Logged {
            inner: Surrogate::new(Cone::STANDARD, Signs::Seeded(4963)),
            calls: vec![],
        });
        let b = alone(&mut s, g, 1, &[Cone::STANDARD.mass(); 2], 2, settings).unwrap();
        let o = run::run_overlapping(&mut s, b, 2, settings).unwrap();
        (o, s.count, s.inner.calls)
    }

    /// A call's geometry's bits, its request and its carried point's bits.
    type Call = (Vec<u64>, Want, Option<[u64; 4]>);

    /// A backend that logs every call.
    struct Logged<E> {
        inner: E,
        calls: Vec<Call>,
    }

    impl<E: Electronic<Carried = Eigenvectors>> Electronic for Logged<E> {
        type Carried = Eigenvectors;

        fn evaluate(
            &mut self,
            geometry: &[f64],
            want: &Want,
            carried: Option<&Self::Carried>,
        ) -> Result<(Point, Self::Carried), electronic::Error> {
            let bits = geometry.iter().map(|x| x.to_bits()).collect();
            let c = carried
                .map(|Eigenvectors(m)| [m[0][0], m[0][1], m[1][0], m[1][1]].map(f64::to_bits));
            self.calls.push((bits, want.clone(), c));
            self.inner.evaluate(geometry, want, carried)
        }
    }

    impl<E: Overlaps<Carried = Eigenvectors>> Overlaps for Logged<E> {
        fn between(
            &mut self,
            a: &Self::Carried,
            b: &Self::Carried,
        ) -> Result<Vec<Vec<f64>>, electronic::Error> {
            self.inner.between(a, b)
        }
    }

    /// Two outcomes are one to the bit, their selections included.
    fn same(a: &run::Outcome<Eigenvectors>, b: &run::Outcome<Eigenvectors>) {
        assert_eq!(a.spawns, b.spawns);
        assert_eq!(a.refusals, b.refusals);
        assert_eq!(a.overlapped, b.overlapped);
        assert_eq!(a.selections, b.selections);
        assert_eq!(a.norm_drift.to_bits(), b.norm_drift.to_bits());
        assert_eq!(a.norm_bound.to_bits(), b.norm_bound.to_bits());
        assert_eq!(a.basis.amplitudes(), b.basis.amplitudes());
        assert_eq!(a.basis.tbfs().len(), b.basis.tbfs().len());
        for (x, y) in a.basis.tbfs().iter().zip(b.basis.tbfs()) {
            assert_eq!(x.gaussian(), y.gaussian());
            assert_eq!(x.point(), y.point());
            assert_eq!(x.carried(), y.carried());
            assert_eq!(x.signs(), y.signs());
        }
    }

    /// The probabilities: four TBFs on the cone in three blocks (two
    /// overlapping on the upper state, one on each state far from them and
    /// from each other), amplitudes 0.6, 0.3i, 0.5 and 0.2 − 0.3i, `S` and
    /// `H` from one step (mode `Overlap`, the far pairs screened). Over 20000 draws from one generator, each block's
    /// kept frequency is within 5 standard errors `√(p(1 − p)/n)` of its
    /// `p_α`, the record's probability is `p_α`, and `c†Sc` after each
    /// selection is the one before within 1e-12. The bar is the binomial
    /// standard error itself: a 5σ excursion has a chance of 6e-7 per block.
    #[test]
    fn each_block_is_kept_with_its_probability() {
        let model = Cone::STANDARD;
        let masses = [model.mass(); 2];
        let mut s = Surrogate::new(model, Signs::Seeded(5424));
        let mode = Coupling::Overlap;
        let tbfs = [
            (vec![-4.0, 0.7], 1),
            (vec![-3.7, 0.9], 1),
            (vec![10.0, -12.0], 0),
            (vec![-16.0, 14.0], 1),
        ]
        .into_iter()
        .map(|(centre, state)| {
            let g = Gaussian::new(centre, vec![20.0, 0.0], 0.0, vec![0.5, 0.5]);
            Tbf::new(&mut s, g, state, &masses, run::couplings(state, 2, mode)).unwrap()
        })
        .collect();
        let c = vec![
            Complex64::new(0.6, 0.0),
            Complex64::new(0.0, 0.3),
            Complex64::new(0.5, 0.0),
            Complex64::new(0.2, -0.3),
        ];
        let mut basis = Basis::new(tbfs, c, mode).with_screen(crate::basis::CENTROID_SCREEN);
        let step = basis.step(&mut s, 2.0).unwrap();
        let (h, sm) = (&step.end.h, &step.end.s);
        let epsilon = 1e-6;
        let found = blocks(h, sm, basis.amplitudes(), epsilon, &[]);
        assert_eq!(found, vec![vec![0, 1], vec![2], vec![3]]);
        let c = basis.amplitudes();
        let population = |b: &[usize]| -> f64 {
            let mut x = Complex64::new(0.0, 0.0);
            for &i in b {
                for &j in b {
                    x += c[i].conj() * sm[(i, j)] * c[j];
                }
            }
            x.re
        };
        let total: f64 = found.iter().map(|b| population(b)).sum();
        let p: Vec<f64> = found.iter().map(|b| population(b) / total).collect();
        let norm = basis.norm();
        let rule = Selection::Energy {
            epsilon,
            seed: 5424,
            stream: 3,
        };
        let mut rng = rule.generator();
        let draws = 20000;
        let mut kept = [0usize; 3];
        let mut worst = 0.0_f64;
        for _ in 0..draws {
            let mut b = basis.clone();
            let x = select(&rule, &mut b, h, sm, 2.0, &mut rng, &[]).expect("three blocks");
            let k = found.iter().position(|f| *f == x.kept).unwrap();
            assert_eq!(x.probability, p[k]);
            kept[k] += 1;
            assert_eq!(b.tbfs().len(), x.kept.len());
            worst = worst.max((b.norm() - norm).abs());
        }
        assert!(worst <= 1e-12, "{worst:e}");
        for (k, &p) in p.iter().enumerate() {
            let f = kept[k] as f64 / draws as f64;
            let se = (p * (1.0 - p) / draws as f64).sqrt();
            assert!(
                (f - p).abs() <= 5.0 * se,
                "block {k}: {f} against {p} ± {se}"
            );
            println!(
                "block {k}: kept {f:.4}, p {p:.4}, {:.2} standard errors",
                (f - p) / se
            );
        }
        println!("|Δ c†Sc| at most {worst:e}");
    }

    /// A draw in mode `Crude`, where `S` couples TBFs of different states and
    /// of different blocks: on the wide cut, the upper state at −1 and −4 and
    /// the lower at 1 and 4, at 200 random amplitudes (seed 6841) of norm 1
    /// under the coupled `S`. `epsilon` 3e-3 parts one TBF from the other
    /// three, on both states, at an overlap of 0.1. After every draw the norm
    /// is 1 within 1e-12, by the basis and by `S` assembled anew from the TBFs
    /// left. The blocks' probabilities, each read from a draw that kept it, sum
    /// to 1 within 1e-14; their own `c†Sc` do not, so that probabilities over
    /// the norm would fail.
    #[test]
    fn a_crude_draw_keeps_the_coupled_norm() {
        const EPSILON: f64 = 3e-3;
        let rule = Selection::Energy {
            epsilon: EPSILON,
            seed: 6841,
            stream: 0,
        };
        let at = [(1, -1.0), (0, 1.0), (1, -4.0), (0, 4.0)];
        let one = [Complex64::new(1.0, 0.0); 4];
        let (mut s, mut basis) = crate::basis::tests::crude(Signs::Seeded(6841), &at, &one);
        let step = basis.step_overlapping(&mut s, 2.0).unwrap();
        let (h, sm) = (&step.end.h, &step.end.s);
        let mut random = ChaCha8Rng::seed_from_u64(6841);
        let mut rng = rule.generator();
        let (mut parted, mut norms, mut sums, mut loose) = (0, 0.0_f64, 0.0_f64, 0.0_f64);
        for _ in 0..200 {
            let mut part = || random.random::<f64>() - 0.5;
            let c: Vec<Complex64> = (0..4).map(|_| Complex64::new(part(), part())).collect();
            let norm = quadratic(sm, &c, &[0, 1, 2, 3]).re.sqrt();
            basis.amplitudes = c.iter().map(|c| c / norm).collect();
            assert!((basis.norm() - 1.0).abs() <= 1e-14);
            let found = blocks(h, sm, basis.amplitudes(), EPSILON, &[]);
            if found.len() == 1 {
                continue;
            }
            let both = |b: &Vec<usize>| b.contains(&0) && b.contains(&1);
            assert!(found.iter().any(both), "{found:?}");
            parted += 1;
            let own: f64 = (found.iter())
                .map(|b| quadratic(sm, basis.amplitudes(), b).re)
                .sum();
            loose = loose.max((own - 1.0).abs());
            let mut p = vec![None; found.len()];
            for _ in 0..10000 {
                let mut b = basis.clone();
                let x = select(&rule, &mut b, h, sm, 2.0, &mut rng, &[]).expect("blocks");
                norms = norms.max((b.norm() - 1.0).abs());
                let k = found.iter().position(|f| *f == x.kept).unwrap();
                if p[k].replace(x.probability).is_none() {
                    b.prepare(&mut s).unwrap();
                    norms = norms.max((b.norm() - 1.0).abs());
                }
                if p.iter().all(Option::is_some) {
                    break;
                }
            }
            let sum: f64 = p.iter().map(|p| p.expect("every block kept")).sum();
            sums = sums.max((sum - 1.0).abs());
        }
        println!(
            "{parted} of 200 parted; |norm - 1| <= {norms:.1e}, |Σp - 1| <= {sums:.1e}, \
             |Σ c†Sc - 1| up to {loose:.2}"
        );
        assert!(parted >= 100 && loose > 1e-2);
        assert!(norms <= 1e-12, "{norms:e}");
        assert!(sums <= 1e-14, "{sums:e}");
    }

    /// `epsilon = 0` couples every pair, so there is one block and nothing
    /// is drawn: on the cone at an offset of one width (spawning on, dt = 2
    /// to t = 600, every mode) the run is the run with no selection to the
    /// bit, with no selection in its record.
    #[test]
    fn epsilon_zero_is_no_selection() {
        for mode in [Coupling::Vector, Coupling::Overlap, Coupling::Crude] {
            let on = Selection::Energy {
                epsilon: 0.0,
                seed: 5424,
                stream: 0,
            };
            let (a, count_a, _) = sampled(&settings(mode, Some(on)));
            let (b, count_b, _) = sampled(&settings(mode, None));
            assert!(a.selections.is_empty());
            same(&a, &b);
            assert_eq!(count_a, count_b);
            assert!(a.spawns.len() > 1, "{mode:?}");
            println!(
                "{mode:?}: {} spawns, {} TBFs, {} evaluations, as with none",
                a.spawns.len(),
                a.basis.tbfs().len(),
                count_a.total
            );
        }
    }

    /// The cone run with selection on at [`epsilon`] (every mode): no
    /// call is made twice (the same geometry, request and carried point:
    /// the rebuilt start of a selection's next step takes every kept pair
    /// from its centroid history), the norm stays within
    /// [`run::Outcome::norm_bound`] plus 1e-12, and a selection drops a TBF;
    /// the run makes fewer evaluations and ends with fewer TBFs than the
    /// run with none. In mode `Crude` (#6232) no overlap is made twice: the
    /// count is one for each two TBFs held at each point, before a selection
    /// there, by the record.
    #[test]
    fn a_selected_run_repeats_no_evaluation() {
        for mode in [Coupling::Vector, Coupling::Overlap, Coupling::Crude] {
            let on = Selection::Energy {
                epsilon: epsilon(mode),
                seed: 5424,
                stream: 0,
            };
            let (o, count, calls) = sampled(&settings(mode, Some(on)));
            let mut seen = HashSet::new();
            for (bits, want, carried) in &calls {
                let key = (
                    bits,
                    &want.gradients,
                    &want.couplings,
                    want.overlap,
                    carried,
                );
                assert!(seen.insert(key), "{mode:?}: evaluated twice: {key:?}");
            }
            assert!(
                o.norm_drift <= o.norm_bound + 1e-12,
                "{mode:?}: drift {:e}, bound {:e}",
                o.norm_drift,
                o.norm_bound
            );
            assert!(o.selections.iter().any(|x| !x.dropped.is_empty()));
            let (plain, uncounted, _) = sampled(&settings(mode, None));
            assert!(
                count.total < uncounted.total && o.basis.tbfs().len() < plain.basis.tbfs().len()
            );
            println!(
                "{mode:?}: {} selections, {} spawns; {} TBFs and {} evaluations at the readout, \
                 against {} and {} with none; drift {:e} within {:e}",
                o.selections.len(),
                o.spawns.len(),
                o.basis.tbfs().len(),
                count.total,
                plain.basis.tbfs().len(),
                uncounted.total,
                o.norm_drift,
                o.norm_bound
            );
            if mode == Coupling::Crude {
                let pairs = |p: usize| {
                    let t = p as f64 * 2.0;
                    let joined = o.spawns.iter().filter(|s| s.joined <= t).count();
                    let dropped = o.selections.iter().filter(|x| x.time < t);
                    let held = 1 + joined - dropped.map(|x| x.dropped.len()).sum::<usize>();
                    held * (held - 1) / 2
                };
                assert_eq!(count.overlaps, (0..=300).map(pairs).sum::<usize>());
                println!("{} overlaps", count.overlaps);
            }
            for x in &o.selections {
                println!("  {x:?}");
            }
        }
    }

    /// Restart: with selection on ([`epsilon`], every mode), a run
    /// stopped between two selections and resumed by a surrogate seeded
    /// otherwise equals the uninterrupted one to the bit, its selections
    /// included, and their output files are byte for byte the same; the
    /// uninterrupted checkpointed run is [`run::run`]'s.
    #[test]
    fn a_resumed_selected_run_is_the_uninterrupted_one() {
        let g = wigner(&mut ChaCha8Rng::seed_from_u64(4962), &cone());
        let model = Cone::STANDARD;
        let masses = [model.mass(); 2];
        let root = std::env::temp_dir().join(format!("fb-aims-5424-{}", std::process::id()));
        for mode in [Coupling::Vector, Coupling::Overlap, Coupling::Crude] {
            let on = Selection::Energy {
                epsilon: epsilon(mode),
                seed: 5424,
                stream: 0,
            };
            let st = settings(mode, Some(on));
            let fresh = || Surrogate::new(model, Signs::Seeded(4963));
            let begin = |s: &mut Surrogate<Cone>| alone(s, g.clone(), 1, &masses, 2, &st).unwrap();
            let files = |name: &str, stop| run::Files {
                dir: root.join(format!("{mode:?}-{name}")),
                every: 10,
                stop,
                ..Default::default()
            };
            let mut s = fresh();
            let b = begin(&mut s);
            let plain = run::run_overlapping(&mut s, b, 2, &st).unwrap();
            let mut s = fresh();
            let b = begin(&mut s);
            let run::Ended::Done(whole) =
                run::start_overlapping(&mut s, b, 2, &st, &files("whole", None)).unwrap()
            else {
                panic!("no stop");
            };
            same(&whole, &plain);
            let points: Vec<usize> = whole
                .selections
                .iter()
                .map(|x| (x.time / st.dt).round() as usize)
                .collect();
            let gap = points
                .windows(2)
                .find(|w| w[1] > w[0] + 1)
                .expect("two selections a point apart or more");
            let stop = gap[0] + 1;
            let mut s = fresh();
            let b = begin(&mut s);
            let ended =
                run::start_overlapping(&mut s, b, 2, &st, &files("cut", Some(stop))).unwrap();
            assert!(matches!(ended, run::Ended::Stopped { point, .. } if point == stop));
            let mut other = Surrogate::new(model, Signs::Seeded(1));
            let (ended, _) = run::resume_overlapping(&mut other, &files("cut", None)).unwrap();
            let run::Ended::Done(cut) = ended else {
                panic!("no stop");
            };
            same(&cut, &whole);
            for name in [run::POPULATIONS, run::TBFS, run::AMPLITUDES] {
                let read = |n: &str| std::fs::read(files(n, None).dir.join(name)).unwrap();
                assert_eq!(read("cut"), read("whole"), "{mode:?} {name}");
            }
            println!("{mode:?}: stopped at point {stop}, between the selections at {points:?}");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The packet of `cut`'s ensemble.
    fn cut_packet() -> Packet {
        Packet {
            state: 1,
            centre: vec![-4.0],
            momentum: vec![20.0],
            alpha: vec![0.5],
        }
    }

    /// The wide cut's settings of these tests: mode `Overlap`, the package's
    /// spawning along `d` but at most two TBFs, dt = 2 to `time`, the
    /// centroid elements. The cap keeps one parent–child pair: the parent on
    /// the upper cone turns at |x| ≈ 10 and passes the spike again about
    /// every 4500 a.u., less than its child's `τ_D`, and would spawn again
    /// before the pair is due.
    fn wide(time: f64, selection: Option<Selection>) -> Settings {
        let st = settings(Coupling::Overlap, selection);
        Settings {
            time,
            spawning: Spawning {
                cap: 2,
                ..st.spawning
            },
            ..st
        }
    }

    /// `cut`'s ensemble's first sample (seed 4961, its surrogate's signs
    /// from 4962) on the wide cut under `settings`.
    fn first_sample(settings: &Settings) -> run::Outcome<Eigenvectors> {
        let g = wigner(&mut ChaCha8Rng::seed_from_u64(4961), &cut_packet());
        let mut s = Surrogate::new(Cut::WIDE, Signs::Seeded(4962));
        let b = alone(&mut s, g, 1, &[Cut::WIDE.mass()], 2, settings).unwrap();
        run::run(&mut s, b, 2, settings).unwrap()
    }

    /// `decoherence(epsilon)`, seed 5428 on stream 0.
    fn decoherence(epsilon: f64) -> Selection {
        Selection::Decoherence {
            epsilon,
            seed: 5428,
            stream: 0,
        }
    }

    /// `τ_D` by hand: forces (0.3, −0.1) and (−0.1, 0.2) at widths 0.5 and
    /// 2 give `Σ ΔF²/4α = 0.16/2 + 0.09/8 = 73/800`, `τ_D = √(800/73)`,
    /// within 1e-14; twice the force difference halves it and four times the
    /// widths double it, each within 1e-15 relative (two roundings); equal
    /// forces give infinity.
    #[test]
    fn the_decoherence_time_by_hand() {
        let (p, c, a) = ([0.3, -0.1], [-0.1, 0.2], [0.5, 2.0]);
        let tau = decoherence_time(&p, &c, &a);
        let hand = (800.0_f64 / 73.0).sqrt();
        assert!((tau - hand).abs() <= 1e-14, "{tau} against {hand}");
        let doubled = decoherence_time(&[0.7, -0.4], &[-0.1, 0.2], &a);
        assert!((doubled - tau / 2.0).abs() <= 1e-15 * tau, "{doubled}");
        let wider = decoherence_time(&p, &c, &[2.0, 8.0]);
        assert!((wider - 2.0 * tau).abs() <= 1e-15 * tau, "{wider}");
        assert_eq!(decoherence_time(&p, &p, &a), f64::INFINITY);
        println!("τ_D {tau} against {hand}; ×2 ΔF {doubled}, ×4 α {wider}");
    }

    /// On the wide cut (the first sample, `epsilon = 0`, so that every pair
    /// is coupled and only the decoherence time separates the two):
    ///
    /// - the child's recorded `τ_D` is the formula over the model's analytic
    ///   forces at the spawn point, `F_± = ∓κ²x/r`, `r = √(κ²x² + λ²b²)`,
    ///   within 1e-12 relative, `x` the parent's centre at the spawn's time
    ///   (the parent run alone to it, spawning off): the surrogate's force
    ///   is `κ cos 2θ`, a difference of squares near `θ = π/4`, good to
    ///   about `ε r / κ|x|`, 2e-14 here;
    /// - the first selection is at the first grid point at or after
    ///   `t_spawn + τ_D` (no region is open there), it separates the pair,
    ///   and one of parent and child is left;
    /// - `Selection::Energy` at the same `epsilon` draws nothing.
    #[test]
    fn the_wide_cut_separates_at_the_decoherence_time() {
        let st = wide(9000.0, Some(decoherence(0.0)));
        let o = first_sample(&st);
        let sp = &o.spawns[0];
        assert_eq!((sp.parent, sp.child, sp.state), (0, 1, 0));
        let off = Settings {
            time: sp.time,
            spawning: Spawning {
                threshold: f64::INFINITY,
                ..st.spawning
            },
            selection: None,
            ..st
        };
        let parent = first_sample(&off);
        assert!(parent.spawns.is_empty());
        let g = parent.basis.tbfs()[0].gaussian();
        let (x, cut) = (g.centre[0], Cut::WIDE);
        let (kappa, lambda) = (cut.cone.kappa, cut.cone.lambda);
        let r = (kappa * kappa * x * x + lambda * lambda * cut.b * cut.b).sqrt();
        let force = kappa * kappa * x / r;
        let analytic = decoherence_time(&[-force], &[force], &g.width);
        let relative = (sp.decoherence - analytic).abs() / analytic;
        assert!(relative <= 1e-12, "{} against {analytic}", sp.decoherence);
        let due = sp.time + sp.decoherence;
        let x0 = &o.selections[0];
        assert!(
            x0.time >= due && x0.time - st.dt < due,
            "{x0:?} due at {due}"
        );
        assert_eq!(x0.separated, vec![(0, 1)]);
        assert_eq!((x0.kept.len(), x0.dropped.len()), (1, 1));
        assert_eq!(o.spawns.iter().filter(|s| s.joined < x0.time).count(), 1);
        let energy = Selection::Energy {
            epsilon: 0.0,
            seed: 5428,
            stream: 0,
        };
        assert!(
            first_sample(&wide(9000.0, Some(energy)))
                .selections
                .is_empty()
        );
        println!(
            "spawn at t = {} (x = {x:e}), τ_D {} against {analytic} ({relative:.1e}); \
             selected at {} for {due}, kept {:?} with p = {}",
            sp.time, sp.decoherence, x0.time, x0.kept, x0.probability
        );
    }

    /// The kept state's frequency: over `cut`'s ensemble's 50 samples on the
    /// wide cut (seed 4961, dt = 2 to t = 25000, `epsilon = 0`, at most two
    /// TBFs) each sample's first selection, if it makes one by the readout,
    /// keeps the child with the probability of its population, so the number keeping it is within 5 standard
    /// errors `√(Σ p_k(1 − p_k))` of `Σ p_k`, the samples' probabilities of
    /// the child. Whether a sample selects by the readout depends on its
    /// `τ_D` alone, not on its draw.
    #[test]
    fn the_child_is_kept_with_its_probability() {
        let st = wide(25000.0, Some(decoherence(0.0)));
        let e = run::ensemble(&Cut::WIDE, &cut_packet(), 50, 4961, &st, &run::pool(2)).unwrap();
        let (mut kept, mut mean, mut var, mut drawn) = (0usize, 0.0, 0.0, 0usize);
        for o in &e.outcomes {
            let Some(x) = o.selections.first() else {
                continue;
            };
            assert_eq!(x.separated, vec![(0, 1)]);
            let child = x.kept == [1];
            let p = if child {
                x.probability
            } else {
                1.0 - x.probability
            };
            kept += usize::from(child);
            mean += p;
            var += p * (1.0 - p);
            drawn += 1;
        }
        assert!(drawn >= 40, "{drawn} of 50 selected");
        let se = var.sqrt();
        assert!(
            (kept as f64 - mean).abs() <= 5.0 * se,
            "{kept} kept the child against {mean} ± {se}"
        );
        println!(
            "{drawn} of 50 selected; {kept} kept the child against Σp = {mean:.3} ± {se:.3} \
             ({:.2} standard errors)",
            (kept as f64 - mean) / se
        );
    }

    /// A backend whose every gradient is zero: equal forces on every state.
    struct Flat<E>(E);

    impl<E: Electronic> Electronic for Flat<E> {
        type Carried = E::Carried;

        fn evaluate(
            &mut self,
            geometry: &[f64],
            want: &Want,
            carried: Option<&Self::Carried>,
        ) -> Result<(Point, Self::Carried), electronic::Error> {
            let (mut point, c) = self.0.evaluate(geometry, want, carried)?;
            for g in point.gradients.iter_mut().flatten() {
                g.iter_mut().for_each(|x| *x = 0.0);
            }
            Ok((point, c))
        }
    }

    /// Equal forces: on the cone's sample behind a backend whose gradients
    /// are zero (both modes, `epsilon` 1e-4), every spawn's `τ_D` is
    /// infinite, and the run under `Selection::Decoherence` is the run
    /// under `Selection::Energy` at the same `epsilon` and seed to the bit,
    /// selections that drop a TBF included.
    #[test]
    fn equal_forces_are_the_energy_selection() {
        let g = wigner(&mut ChaCha8Rng::seed_from_u64(4961), &cut_packet());
        let flat = |rule: Selection, mode: Coupling| {
            let st = Settings {
                time: 3000.0,
                ..settings(mode, Some(rule))
            };
            let mut s = Flat(Surrogate::new(Cut::WIDE, Signs::Seeded(4962)));
            let b = alone(&mut s, g.clone(), 1, &[Cut::WIDE.mass()], 2, &st).unwrap();
            run::run(&mut s, b, 2, &st).unwrap()
        };
        for mode in [Coupling::Vector, Coupling::Overlap] {
            let energy = Selection::Energy {
                epsilon: 1e-4,
                seed: 5428,
                stream: 0,
            };
            let a = flat(energy, mode);
            let b = flat(decoherence(1e-4), mode);
            assert!(!a.spawns.is_empty(), "{mode:?}");
            assert!(a.spawns.iter().all(|sp| sp.decoherence == f64::INFINITY));
            assert!(
                a.selections.iter().any(|x| !x.dropped.is_empty()),
                "{mode:?}"
            );
            same(&a, &b);
            println!(
                "{mode:?}: {} spawns, {} selections, as under Energy",
                a.spawns.len(),
                a.selections.len()
            );
        }
    }

    /// Restart: the wide cut's run (as in
    /// [`the_wide_cut_separates_at_the_decoherence_time`]) stopped between
    /// the spawn and its selection, and resumed by a surrogate seeded
    /// otherwise, equals the uninterrupted one to the bit, its selection
    /// included, and their output files are byte for byte the same.
    #[test]
    fn a_resumed_run_keeps_its_pending_time() {
        let st = wide(9000.0, Some(decoherence(0.0)));
        let g = wigner(&mut ChaCha8Rng::seed_from_u64(4961), &cut_packet());
        let root = std::env::temp_dir().join(format!("fb-aims-5428-{}", std::process::id()));
        let fresh = || Surrogate::new(Cut::WIDE, Signs::Seeded(4962));
        let begin =
            |s: &mut Surrogate<Cut>| alone(s, g.clone(), 1, &[Cut::WIDE.mass()], 2, &st).unwrap();
        let files = |name: &str, stop| run::Files {
            dir: root.join(name),
            every: 500,
            stop,
            ..Default::default()
        };
        let mut s = fresh();
        let b = begin(&mut s);
        let run::Ended::Done(whole) = run::start(&mut s, b, 2, &st, &files("whole", None)).unwrap()
        else {
            panic!("no stop");
        };
        same(&whole, &first_sample(&st));
        let spawned = whole.spawns[0].time;
        let selected = whole.selections[0].time;
        let stop = ((spawned + selected) / 2.0 / st.dt).round() as usize;
        let mut s = fresh();
        let b = begin(&mut s);
        let ended = run::start(&mut s, b, 2, &st, &files("cut", Some(stop))).unwrap();
        assert!(matches!(ended, run::Ended::Stopped { point, .. } if point == stop));
        let mut other = Surrogate::new(Cut::WIDE, Signs::Seeded(1));
        let (ended, _) = run::resume(&mut other, &files("cut", None)).unwrap();
        let run::Ended::Done(cut) = ended else {
            panic!("no stop");
        };
        same(&cut, &whole);
        for name in [run::POPULATIONS, run::TBFS, run::AMPLITUDES] {
            let read = |n: &str| std::fs::read(files(n, None).dir.join(name)).unwrap();
            assert_eq!(read("cut"), read("whole"), "{name}");
        }
        println!(
            "spawned at {spawned}, stopped at t = {}, selected at {selected}",
            stop as f64 * st.dt
        );
        std::fs::remove_dir_all(&root).unwrap();
    }
}
