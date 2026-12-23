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

use std::collections::HashMap;

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::basis::{Basis, Matrix};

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
}

impl Selection {
    /// The generator of the run's draws, at its start.
    pub(crate) fn generator(&self) -> ChaCha8Rng {
        let Selection::Energy { seed, stream, .. } = *self;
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
}

/// `c†Ac` over the indices `of`.
fn quadratic(a: &Matrix, c: &[Complex64], of: &[usize]) -> Complex64 {
    of.iter()
        .flat_map(|&i| of.iter().map(move |&j| c[i].conj() * a[(i, j)] * c[j]))
        .sum()
}

/// The connected components of the coupling graph of `h` and `s` at
/// amplitudes `c`: an edge where `|H_ij − Ē S_ij| ≥ epsilon`,
/// `Ē = Re(c†Hc) / c†Sc`. Each block ascending, the blocks by their first index.
pub fn blocks(h: &Matrix, s: &Matrix, c: &[Complex64], epsilon: f64) -> Vec<Vec<usize>> {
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
                if block[j] == usize::MAX && (h[(i, j)] - mean * s[(i, j)]).norm() >= epsilon {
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
/// and `h`, at `time`: with more than one block ([`blocks`]), one uniform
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
) -> Option<Selected> {
    let Selection::Energy { epsilon, .. } = *selection;
    let c = basis.amplitudes();
    assert!(
        h.dim() == c.len() && s.dim() == c.len(),
        "S and H of the basis's dimension"
    );
    let blocks = blocks(h, s, c, epsilon);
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
    let dropped: Vec<usize> = all.into_iter().filter(|i| !kept.contains(i)).collect();
    let scale = (norm / populations[chosen]).sqrt();
    let new: HashMap<usize, usize> = kept.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    basis.tbfs = kept.iter().map(|&i| basis.tbfs[i].clone()).collect();
    basis.amplitudes = kept.iter().map(|&i| basis.amplitudes[i] * scale).collect();
    // `kept` is ascending, so a pair's lower index stays the lower.
    basis.centroids = std::mem::take(&mut basis.centroids)
        .into_iter()
        .filter_map(|((i, j), c)| Some(((*new.get(&i)?, *new.get(&j)?), c)))
        .collect();
    basis.cache = None;
    Some(Selected {
        time,
        kept,
        dropped,
        probability: populations[chosen] / total,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    use crate::basis::{Coupling, Elements};
    use crate::electronic::{self, Eigenvectors, Electronic, Point, Signs, Surrogate, Want};
    use crate::gaussian::Gaussian;
    use crate::grid::Packet;
    use crate::model::{Cone, Diabatic};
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
        }
    }

    /// The run of the cone's packet's first sample (seed 4962, its
    /// surrogate's signs from 4963) under `settings`, its evaluations
    /// counted and logged.
    fn sampled(settings: &Settings) -> (run::Outcome<Eigenvectors>, usize, Vec<Call>) {
        let g = wigner(&mut ChaCha8Rng::seed_from_u64(4962), &cone());
        let mut s = run::Counted::new(Logged {
            inner: Surrogate::new(Cone::STANDARD, Signs::Seeded(4963)),
            calls: vec![],
        });
        let b = alone(&mut s, g, 1, &[Cone::STANDARD.mass(); 2], 2, settings).unwrap();
        let o = run::run(&mut s, b, 2, settings).unwrap();
        (o, s.count.total, s.inner.calls)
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
        let found = blocks(h, sm, basis.amplitudes(), epsilon);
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
            let x = select(&rule, &mut b, h, sm, 2.0, &mut rng).expect("three blocks");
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

    /// `epsilon = 0` couples every pair, so there is one block and nothing
    /// is drawn: on the cone at an offset of one width (spawning on, dt = 2
    /// to t = 600, both modes) the run is the run with no selection to the
    /// bit, with no selection in its record.
    #[test]
    fn epsilon_zero_is_no_selection() {
        for mode in [Coupling::Vector, Coupling::Overlap] {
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
                "{mode:?}: {} spawns, {} TBFs, {count_a} evaluations, as with none",
                a.spawns.len(),
                a.basis.tbfs().len()
            );
        }
    }

    /// The cone run with selection on at `epsilon` 1e-4 (both modes): no
    /// call is made twice (the same geometry, request and carried point:
    /// the rebuilt start of a selection's next step takes every kept pair
    /// from its centroid history), the norm stays within
    /// [`run::Outcome::norm_bound`] plus 1e-12, and a selection drops a TBF;
    /// the run makes fewer evaluations and ends with fewer TBFs than the
    /// run with none.
    #[test]
    fn a_selected_run_repeats_no_evaluation() {
        for mode in [Coupling::Vector, Coupling::Overlap] {
            let on = Selection::Energy {
                epsilon: 1e-4,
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
            assert!(count < uncounted && o.basis.tbfs().len() < plain.basis.tbfs().len());
            println!(
                "{mode:?}: {} selections, {} spawns; {} TBFs and {count} evaluations at the readout, \
                 against {} and {uncounted} with none; drift {:e} within {:e}",
                o.selections.len(),
                o.spawns.len(),
                o.basis.tbfs().len(),
                plain.basis.tbfs().len(),
                o.norm_drift,
                o.norm_bound
            );
            for x in &o.selections {
                println!("  {x:?}");
            }
        }
    }

    /// Restart: with selection on (`epsilon` 1e-4, both modes), a run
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
        for mode in [Coupling::Vector, Coupling::Overlap] {
            let on = Selection::Energy {
                epsilon: 1e-4,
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
            };
            let mut s = fresh();
            let b = begin(&mut s);
            let plain = run::run(&mut s, b, 2, &st).unwrap();
            let mut s = fresh();
            let b = begin(&mut s);
            let run::Ended::Done(whole) =
                run::start(&mut s, b, 2, &st, &files("whole", None)).unwrap()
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
            let ended = run::start(&mut s, b, 2, &st, &files("cut", Some(stop))).unwrap();
            assert!(matches!(ended, run::Ended::Stopped { point } if point == stop));
            let mut other = Surrogate::new(model, Signs::Seeded(1));
            let (ended, _) = run::resume(&mut other, &files("cut", None)).unwrap();
            let run::Ended::Done(cut) = ended else {
                panic!("no stop");
            };
            same(&cut, &whole);
            for name in [run::POPULATIONS, run::TBFS] {
                let read = |n: &str| std::fs::read(files(n, None).dir.join(name)).unwrap();
                assert_eq!(read("cut"), read("whole"), "{mode:?} {name}");
            }
            println!("{mode:?}: stopped at point {stop}, between the selections at {points:?}");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }
}
