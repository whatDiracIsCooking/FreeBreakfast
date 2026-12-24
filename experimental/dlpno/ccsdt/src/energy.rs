//! The pipeline end to end: the three amplitudes' iterations and the
//! energy's parts (#6254).
//!
//! 1. `fb_dlpno_ccsd::energy::converge`: the pairs, their spaces and blocks,
//!    DLPNO-CCSD's amplitudes;
//! 2. [`t0`]: the triples, their classes and spaces, where T3 starts;
//! 3. [`Equations::new`]: the triples' blocks, as many as `store` may hold;
//! 4. [`Equations::solve`]: T1, the strong pairs' T2 and T3 together;
//! 5. the energy and its corrections, [`Energy`].
//!
//! [`dlpno_ccsdt`] is all of it and [`correlate`] the same over orbitals
//! already made. `notes/energy.md` is the account.

use std::time::{Duration, Instant};

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::dress::{self as ccsd_dress, coulomb};
use fb_dlpno_ccsd::energy::{self as ccsd, Amplitudes};
use fb_dlpno_ccsd::linalg::add;
use fb_dlpno_ccsd::pno_integrals::Source;
use fb_dlpno_ccsd::r2_fock;
use fb_dlpno_mp2::energy::{self as mp2, Orbitals};
use fb_dlpno_mp2::molecules::TestMolecule;
use rayon::prelude::*;

use crate::dense::remove_symmetric;
use crate::dress::dress;
use crate::feedback::{self, Parts};
use crate::ladder::pp_term;
use crate::overlaps::Overlaps;
use crate::pairs_coupling;
use crate::quadratic::{intermediates, quadratic_term};
use crate::ring::ring_term;
use crate::source_hole::source_hole_term;
use crate::source_particle::source_particle_term;
use crate::store::{History, Store, bytes_in, bytes_of};
use crate::t0::{T0, t0};
use crate::thresholds::CcsdtThresholds;
use crate::triples::Triples;

pub use crate::store::Limits;

/// The triples whose parts of the singles and doubles residuals are held at
/// once. A constant, so that the sums do not depend on the threads.
const CHUNK: usize = 256;

/// Where [`Equations::solve`] stops: every condition has to hold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solver {
    /// The norm of the singles and the strong pairs' doubles residual is at
    /// most this,
    pub singles_doubles: f64,
    /// that of the triples', over the stored i ≤ j ≤ k, at most this,
    pub triples: f64,
    /// and the energy's change in the last update at most this, hartree.
    pub energy: f64,
    /// The most updates; needing more is
    /// [`Error::max_iterations_exceeded`].
    pub max_iterations: usize,
}

impl Default for Solver {
    /// 1e-9, 1e-8, 1e-10 Eh and 60 updates.
    fn default() -> Self {
        Solver {
            singles_doubles: 1e-9,
            triples: 1e-8,
            energy: 1e-10,
            max_iterations: 60,
        }
    }
}

/// The amplitudes, or their residuals.
#[derive(Clone, Debug)]
pub struct Iterate {
    /// The singles and doubles; a weak pair's residual is empty.
    pub pairs: Amplitudes,
    /// Per triple, `t_ijk^abc` at `a + n (b + n c)` in its space.
    pub t3: Vec<Vec<f64>>,
}

impl Iterate {
    /// The residual's norms, over the singles and doubles and over the
    /// triples.
    #[must_use]
    pub fn norms(&self) -> [f64; 2] {
        let square = |r: &[Vec<f64>]| r.iter().flatten().map(|x| x * x).sum::<f64>();
        let pairs = square(&self.pairs.t1) + square(&self.pairs.t2);
        [pairs.sqrt(), square(&self.t3).sqrt()]
    }
}

/// The steps of a triple in an iteration, the order of [`Terms`].
pub const TERMS: [&str; 11] = [
    "rebuild",
    "dress",
    "doubles",
    "source_particle",
    "source_hole",
    "pairs_coupling",
    "ladder",
    "ring",
    "quadratic",
    "symmetrize",
    "feedback",
];

/// The time of each of [`TERMS`], summed over the triples and the threads:
/// thread time, not wall time.
pub type Terms = [Duration; TERMS.len()];

/// Each step of the iterations, wall time over all of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IterationTimings {
    /// The singles and doubles residuals of CCSD.
    pub singles_doubles: Duration,
    /// Every pair's `r2_fock::parts`, made again for the triples.
    pub pairs: Duration,
    /// [`intermediates`].
    pub intermediates: Duration,
    /// The loop over the triples, whose thread time is [`Self::terms`].
    pub triples: Duration,
    /// The updates, the extrapolation and the energy.
    pub update: Duration,
    /// Where the triples' time goes.
    pub terms: Terms,
}

/// The triples' equations of one molecule at one set of thresholds, over
/// DLPNO-CCSD's.
#[derive(Debug)]
pub struct Equations<'a> {
    /// CCSD's: the pairs, the spaces of the singles and doubles.
    pub ccsd: &'a ccsd::Equations,
    /// The triples and their spaces, none of which is empty.
    pub overlaps: &'a Overlaps<'a>,
    /// Per kept pair, weak ones too, `(ia|jb)` in its PNOs.
    exchange: Vec<Vec<f64>>,
    /// Per triple, its undressed blocks: the one place the iterations take
    /// them from.
    pub store: Store<'a>,
    /// The bytes the DIIS vectors may take.
    history: usize,
}

impl<'a> Equations<'a> {
    /// The equations of the triples of `overlaps`, the blocks that fit
    /// `limits` made. `lmo_fock` is the LMOs' Fock matrix, `n_lmo × n_lmo`,
    /// hartree.
    ///
    /// # Errors
    ///
    /// A metric block that is not positive definite.
    #[debug_requires(overlaps.spaces.iter().all(|s| !s.is_empty()), "every triple has a space")]
    pub fn new(
        source: Source<'a>,
        ccsd: &'a ccsd::Equations,
        overlaps: &'a Overlaps<'a>,
        lmo_fock: &'a [f64],
        limits: &Limits,
    ) -> Result<Equations<'a>> {
        let [blocks, history] = limits.now();
        Ok(Equations {
            ccsd,
            overlaps,
            exchange: ccsd.pairs.par_iter().map(|(b, _)| b.exchange()).collect(),
            store: Store::new(source, overlaps, lmo_fock, blocks)?,
            history,
        })
    }

    /// The three residuals at `t`, a weak pair's empty, and the time each
    /// step took added to `timings`.
    ///
    /// # Errors
    ///
    /// [`Store::blocks`]'s.
    #[debug_requires(eq!(t.t3.len(), self.overlaps.triples.len()), "each triple has its amplitudes")]
    pub fn residual(&self, t: &Iterate, timings: &mut IterationTimings) -> Result<Iterate> {
        let mut clock = Instant::now();
        let mut lap = || std::mem::replace(&mut clock, Instant::now()).elapsed();
        let (ccsd, overlaps) = (self.ccsd, self.overlaps);
        let Amplitudes { t1, t2 } = &t.pairs;
        let mut r = Iterate {
            pairs: ccsd.residual(&t.pairs),
            t3: Vec::with_capacity(t.t3.len()),
        };
        timings.singles_doubles += lap();

        let x = coulomb(&ccsd.slabs, t1, ccsd.naux);
        let part = |(p, (blocks, fock)): (usize, &(_, _))| {
            let singles = ccsd.bases.singles_in_pair(p, t1);
            let (blocks, fock) = ccsd_dress::dress(blocks, fock, &singles, &x);
            r2_fock::parts(&blocks, &fock, &t2[p])
        };
        let parts: Vec<_> = ccsd.pairs.par_iter().enumerate().map(part).collect();
        let hole = r2_fock::hole_fock(&ccsd.bases, &parts);
        timings.pairs += lap();

        let v = intermediates(overlaps, &self.exchange, &t.t3);
        timings.intermediates += lap();

        let iterate = pairs_coupling::Iterate {
            t3: &t.t3,
            parts: &parts,
            hole: &hole,
            f_cut: ccsd.f_cut,
        };
        let one = |at: usize| -> Result<(Vec<f64>, Parts, Terms)> {
            let mut terms = Terms::default();
            let mut clock = Instant::now();
            let mut lap = |term: usize| {
                terms[term] += std::mem::replace(&mut clock, Instant::now()).elapsed();
            };
            let own = self.store.blocks(at)?;
            lap(0);
            let to = overlaps.target(at);
            let (blocks, fock) = dress(overlaps, at, &to, &own.0, &own.1, t1, &x);
            drop(own);
            lap(1);
            let doubles = overlaps.doubles_in(at, &to, t2);
            let summed = doubles.spin_summed();
            lap(2);
            let mut sum = source_particle_term(&blocks, &doubles);
            lap(3);
            add(&mut sum, 1.0, &source_hole_term(&blocks, &fock, &doubles));
            lap(4);
            let coupled =
                pairs_coupling::term(overlaps, at, &to, &blocks, &fock, &doubles, &iterate);
            add(&mut sum, 1.0, &coupled);
            lap(5);
            add(&mut sum, 1.0, &pp_term(&blocks, &doubles, &t.t3[at]));
            lap(6);
            let ring = ring_term(overlaps, at, &to, &blocks, &doubles, &summed, &t.t3);
            add(&mut sum, 1.0, &ring);
            lap(7);
            let quadratic = quadratic_term(overlaps, at, &to, &doubles, t2, &v);
            add(&mut sum, 1.0, &quadratic);
            lap(8);
            let sum = remove_symmetric(&sum, to.len());
            lap(9);
            let t3 = &t.t3[at];
            let back = feedback::parts(overlaps, at, &to, &blocks, &fock, t3, &ccsd.strong);
            lap(10);
            Ok((sum, back, terms))
        };
        for start in (0..t.t3.len()).step_by(CHUNK) {
            let chunk = start..(start + CHUNK).min(t.t3.len());
            let made: Vec<_> = chunk.into_par_iter().map(one).collect::<Result<_>>()?;
            for (r3, back, terms) in made {
                back.add_to(&mut r.pairs);
                r.t3.push(r3);
                for (all, term) in timings.terms.iter_mut().zip(terms) {
                    *all += term;
                }
            }
        }
        timings.triples += lap();
        Ok(r)
    }

    /// `t` after one Jacobi update against `r`: CCSD's, and
    /// `t_ijk^abc − R / (f_aa + f_bb + f_cc − F_ii − F_jj − F_kk)`.
    #[debug_requires(eq!(r.t3.len(), t.t3.len()), "each triple has its residual")]
    #[must_use]
    pub fn updated(&self, t: &Iterate, r: &Iterate) -> Iterate {
        let overlaps = self.overlaps;
        let next = |(at, (t, r)): (usize, (&Vec<f64>, &Vec<f64>))| {
            let space = &overlaps.spaces[at];
            let e: Vec<f64> = space
                .fock
                .iter()
                .step_by(space.len() + 1)
                .copied()
                .collect();
            let lmos = overlaps.triples.triples[at].lmos;
            let occupied: f64 = lmos.iter().map(|&i| self.ccsd.fock_diagonal[i]).sum();
            let mut next = Vec::with_capacity(t.len());
            for c in &e {
                for b in &e {
                    next.extend(e.iter().map(|a| a + b + c - occupied));
                }
            }
            for ((next, t), r) in next.iter_mut().zip(t).zip(r) {
                *next = t - r / *next;
            }
            next
        };
        let pairs = t.t3.par_iter().zip(&r.t3).enumerate();
        Iterate {
            pairs: self.ccsd.updated(&t.pairs, &r.pairs),
            t3: pairs.map(next).collect(),
        }
    }

    /// The amplitudes from `start`: Jacobi updates with DIIS over the
    /// singles, the strong pairs' doubles and the triples, until all of
    /// `solver`'s tolerances are met. No energy change is known before the
    /// first update, so there is at least one.
    ///
    /// # Errors
    ///
    /// [`Error::max_iterations_exceeded`] after `solver`'s updates, and
    /// [`Store::blocks`]'s.
    pub fn solve(&self, start: Iterate, solver: &Solver) -> Result<Solution> {
        self.solve_watched(start, solver, &mut |_| ())
    }

    /// [`Equations::solve`], with every residual handed to `watch` as
    /// [`Progress::Residual`].
    ///
    /// # Errors
    ///
    /// As [`Equations::solve`].
    pub fn solve_watched(
        &self,
        start: Iterate,
        solver: &Solver,
        watch: &mut dyn FnMut(Progress<'_>),
    ) -> Result<Solution> {
        let (n_lmo, strong) = (self.ccsd.bases.n_lmo, &self.ccsd.strong);
        // What is extrapolated: the weak pairs' doubles are constants.
        let varied = |x: Iterate| -> [Vec<Vec<f64>>; 2] {
            let t2 = x.pairs.t2.into_iter().zip(strong);
            let t2 = t2.filter(|(_, strong)| **strong).map(|(x, _)| x);
            [x.pairs.t1.into_iter().chain(t2).collect(), x.t3]
        };
        let of_strong = start.pairs.t2.iter().zip(strong).filter(|(_, s)| **s);
        let of_strong: usize = of_strong.map(|(x, _)| 8 * x.len()).sum();
        let pairs = bytes_in(&start.pairs.t1) + of_strong;
        let mut history = History::new(self.history, pairs, bytes_in(&start.t3));
        let mut timings = IterationTimings::default();
        let mut t = start;
        let mut energy = self.ccsd.energy(&t.pairs);
        let mut change = f64::INFINITY;
        for iterations in 0..solver.max_iterations {
            history.make_room();
            let r = self.residual(&t, &mut timings)?;
            let residual @ [pairs, triples] = r.norms();
            watch(Progress::Residual {
                updates: iterations,
                e_strong: energy,
                residual,
                timings: &timings,
            });
            if pairs <= solver.singles_doubles
                && triples <= solver.triples
                && change <= solver.energy
            {
                return Ok(Solution {
                    amplitudes: t,
                    iterations,
                    residual,
                    timings,
                    vectors: history.vectors(),
                    history: history.peak(),
                });
            }
            let clock = Instant::now();
            let update = varied(self.updated(&t, &r));
            t.t3 = Vec::new();
            let [new, t3] = history.next(update, varied(r));
            t.t3 = t3;
            let mut new = new.into_iter();
            t.pairs.t1 = new.by_ref().take(n_lmo).collect();
            for (x, _) in t.pairs.t2.iter_mut().zip(strong).filter(|(_, s)| **s) {
                *x = new.next().unwrap_or_default();
            }
            let last = std::mem::replace(&mut energy, self.ccsd.energy(&t.pairs));
            change = (energy - last).abs();
            timings.update += clock.elapsed();
        }
        Err(Error::max_iterations_exceeded(format!(
            "the DLPNO-CCSDT residuals are above {:e} (singles and doubles) or {:e} (triples), \
             or the energy still moves, after {} updates",
            solver.singles_doubles, solver.triples, solver.max_iterations
        )))
    }
}

/// What a run has just finished, for who waits on it.
#[derive(Clone, Copy, Debug)]
pub enum Progress<'a> {
    /// DLPNO-CCSD.
    Ccsd(&'a ccsd::Energy),
    /// The (T0) energies: the kept triples, and how many were dropped.
    Triples {
        /// As [`Energy::triples`].
        kept: &'a [TripleEnergy],
        /// As [`Energy::triples_dropped`].
        dropped: usize,
    },
    /// The held blocks. No history is in it yet.
    Blocks(&'a Storage),
    /// One residual of the iterations.
    Residual {
        /// The updates before it.
        updates: usize,
        /// The strong pairs' energy at its amplitudes, hartree.
        e_strong: f64,
        /// [`Iterate::norms`].
        residual: [f64; 2],
        /// The iterations' times up to it.
        timings: &'a IterationTimings,
    },
}

/// [`Equations::solve`]'s answer.
#[derive(Clone, Debug)]
pub struct Solution {
    /// The converged amplitudes.
    pub amplitudes: Iterate,
    /// The updates taken.
    pub iterations: usize,
    /// [`Iterate::norms`] at them.
    pub residual: [f64; 2],
    /// Where the time went.
    pub timings: IterationTimings,
    /// [`History::vectors`],
    pub vectors: usize,
    /// and [`History::peak`].
    pub history: usize,
}

/// One kept triple.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TripleEnergy {
    /// The LMOs i ≤ j ≤ k.
    pub lmos: [usize; 3],
    /// Whether it is iterated in the strong triples' TNOs or the weak ones'.
    pub strong: bool,
    /// Its (T0) energy in the TNOs of `t_cut_tno`, hartree,
    pub accurate: f64,
    /// and in the ones it is iterated in.
    pub iterated: f64,
    /// Those TNOs. A triple with none has no amplitudes and is not iterated.
    pub tnos: usize,
    /// The redundant PAOs of its domain.
    pub paos: usize,
    /// The fitting functions of its domain.
    pub aux: usize,
}

/// What the triples hold, bytes, and what [`crate::store`] chose; the pairs'
/// is `ccsd::Storage`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Storage {
    /// The triples whose blocks are held,
    pub held: usize,
    /// and the ones whose are rebuilt in every iteration, one a thread. The
    /// time is the term `rebuild` of [`Terms`].
    pub rebuilt: usize,
    /// The held blocks, their metric factors and Fock blocks with them.
    pub blocks: usize,
    /// What holding every triple's would take.
    pub blocks_wanted: usize,
    /// The most blocks at once, held and rebuilt.
    pub blocks_peak: usize,
    /// The triples amplitudes.
    pub t3: usize,
    /// The DIIS vectors the triples are extrapolated over; 0 when they take
    /// their Jacobi updates.
    pub vectors: usize,
    /// The longest DIIS history: updates and residuals of what is
    /// extrapolated.
    pub history: usize,
}

/// Each stage's wall time, after CCSD's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Timings {
    /// The triples' list and domains, and [`t0`].
    pub t0: Duration,
    /// The held triples' blocks.
    pub blocks: Duration,
    /// Every iteration,
    pub iterations: Duration,
    /// and its steps.
    pub steps: IterationTimings,
}

/// The DLPNO-CCSDT correlation energy and what the close-out tabulates.
/// Energies in hartree.
#[derive(Clone, Debug)]
pub struct Energy {
    /// `E_strong`: the strong pairs' energies at the CCSDT singles and
    /// doubles, in their PNOs.
    pub e_strong: f64,
    /// `E_weak`: the weak pairs' SC-LMP2 energies.
    pub e_weak: f64,
    /// `ΔE_PNO` of the strong pairs.
    pub delta_e_pno: f64,
    /// `ΔE_crude`, the pairs the crude pass dropped.
    pub delta_e_crude: f64,
    /// `ΔE_DIP`, the prescreened pairs.
    pub delta_e_dip: f64,
    /// `ΔE_TNO`: what the iterated TNOs leave out of the (T0) energy.
    pub delta_e_tno: f64,
    /// `ΔE_screened`: the dropped triples' (T0) energies.
    pub delta_e_screened: f64,
    /// The (T0) energy at the CCSD amplitudes, no part of the sum.
    pub e_t0: f64,
    /// DLPNO-CCSD of the same run: its energy, the pairs, its timings and
    /// storage.
    pub ccsd: ccsd::Energy,
    /// Every kept triple, strong and weak.
    pub triples: Vec<TripleEnergy>,
    /// Triples the screening dropped.
    pub triples_dropped: usize,
    /// The updates after CCSD's.
    pub iterations: usize,
    /// The residual's norms at the end: the singles and doubles', the
    /// triples'.
    pub residual: [f64; 2],
    /// Each stage's wall time.
    pub timings: Timings,
    /// What the triples held.
    pub storage: Storage,
}

impl Energy {
    /// `E = E_strong + E_weak + ΔE_PNO + ΔE_crude + ΔE_DIP + ΔE_TNO +
    /// ΔE_screened`.
    #[must_use]
    pub fn correlation(&self) -> f64 {
        self.e_strong
            + self.e_weak
            + self.delta_e_pno
            + self.delta_e_crude
            + self.delta_e_dip
            + self.delta_e_tno
            + self.delta_e_screened
    }

    /// The strong triples, or the weak ones, counted.
    #[must_use]
    pub fn count(&self, strong: bool) -> usize {
        self.triples.iter().filter(|t| t.strong == strong).count()
    }

    /// The mean TNOs of the strong triples, or of the weak ones; zero when
    /// there is none.
    #[must_use]
    pub fn mean_tnos(&self, strong: bool) -> f64 {
        let of = self.triples.iter().filter(|t| t.strong == strong);
        of.map(|t| t.tnos).sum::<usize>() as f64 / self.count(strong).max(1) as f64
    }
}

/// The frozen-core DLPNO-CCSDT correlation energy of `molecule` (over its own
/// DF-RHF, cc-pVDZ and cc-pVDZ-JKFIT) at `thresholds` and the default
/// [`Limits`].
///
/// # Errors
///
/// A basis that cannot be read, and every stage's numerical failure.
pub fn dlpno_ccsdt(molecule: &TestMolecule, thresholds: &CcsdtThresholds) -> Result<Energy> {
    correlate(&mp2::orbitals(molecule)?, thresholds, &Limits::default())
}

/// [`dlpno_ccsdt`] over orbitals already made, within `limits`.
///
/// # Errors
///
/// As [`dlpno_ccsdt`], past the orbitals.
pub fn correlate(
    orbitals: &Orbitals,
    thresholds: &CcsdtThresholds,
    limits: &Limits,
) -> Result<Energy> {
    correlate_watched(orbitals, thresholds, limits, &mut |_| ())
}

/// [`correlate`], with each stage and residual handed to `watch` as it ends.
///
/// # Errors
///
/// As [`correlate`].
pub fn correlate_watched(
    orbitals: &Orbitals,
    thresholds: &CcsdtThresholds,
    limits: &Limits,
    watch: &mut dyn FnMut(Progress<'_>),
) -> Result<Energy> {
    let c = ccsd::converge(orbitals, &thresholds.ccsd)?;
    watch(Progress::Ccsd(&c.energy));
    let mut timings = Timings::default();
    let mut clock = Instant::now();
    let mut lap = || std::mem::replace(&mut clock, Instant::now()).elapsed();

    let source = Source {
        metric: &orbitals.metric,
        slabs: &c.pairs.transformed.slabs,
        like: &c.like,
    };
    let bases = &c.equations.bases;
    let listed = Triples::new(orbitals, &c.pairs, thresholds)?;
    let mut t0 = t0(&source, orbitals, bases, listed, &c.amplitudes, thresholds)?;
    let of_all = [t0.energy(), t0.delta_e_tno(), t0.delta_e_screened()];
    let [e_t0, delta_e_tno, delta_e_screened] = of_all;
    let triples = kept(&t0);
    without_empty(&mut t0);
    timings.t0 = lap();
    watch(Progress::Triples {
        kept: &triples,
        dropped: t0.dropped.len(),
    });

    let overlaps = Overlaps::new(&orbitals.paos, bases, &t0.triples, &t0.spaces);
    let fock = &orbitals.lmos.fock;
    let equations = Equations::new(source, &c.equations, &overlaps, fock, limits)?;
    timings.blocks = lap();
    let store = &equations.store;
    let all = 0..overlaps.triples.len();
    let mut storage = Storage {
        held: store.held(),
        rebuilt: all.len() - store.held(),
        blocks: store.bytes(),
        blocks_wanted: all.map(|t| bytes_of(&overlaps, t)).sum(),
        t3: bytes_in(&t0.t3),
        ..Storage::default()
    };
    watch(Progress::Blocks(&storage));

    let start = Iterate {
        pairs: c.amplitudes,
        t3: t0.t3,
    };
    let solution = equations.solve_watched(start, &Solver::default(), watch)?;
    timings.iterations = lap();
    timings.steps = solution.timings;

    storage.blocks_peak = equations.store.peak();
    storage.vectors = solution.vectors;
    storage.history = solution.history;
    Ok(Energy {
        e_strong: c.equations.energy(&solution.amplitudes.pairs),
        e_weak: c.energy.e_weak,
        delta_e_pno: c.energy.delta_e_pno,
        delta_e_crude: c.energy.delta_e_crude,
        delta_e_dip: c.energy.delta_e_dip,
        delta_e_tno,
        delta_e_screened,
        e_t0,
        triples,
        triples_dropped: t0.dropped.len(),
        iterations: solution.iterations,
        residual: solution.residual,
        timings,
        storage,
        ccsd: c.energy,
    })
}

/// Every triple the screening kept.
fn kept(t0: &T0) -> Vec<TripleEnergy> {
    let each = t0.triples.triples.iter().enumerate();
    each.map(|(t, triple)| TripleEnergy {
        lmos: triple.lmos,
        strong: t0.strong[t],
        accurate: t0.accurate[t],
        iterated: t0.iterated[t],
        tnos: t0.spaces[t].len(),
        paos: triple.paos.len(),
        aux: triple.aux.len(),
    })
    .collect()
}

/// Takes the triples with no TNO out of what is iterated: they have no
/// amplitudes, and an absent triple's are zero.
fn without_empty(t0: &mut T0) {
    let keep: Vec<bool> = t0.spaces.iter().map(|s| !s.is_empty()).collect();
    t0.triples.retain(&keep);
    t0.spaces.retain(|s| !s.is_empty());
    t0.t3.retain(|t| !t.is_empty());
}
