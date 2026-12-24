//! The amplitudes and the relaxed CI vector (#6326).
//!
//! **At a fixed CI vector c** the unknowns are one vector: `fb_dlpno_ccsd`'s
//! singles outside the region and its strong doubles, and the orthogonal
//! amplitudes `t̃` of every part of [`Spaces`], an LMO's `ia` inside the
//! region among them. A step is `R̃ / max(d, 0.1)` for the parts and
//! [`Closed::updated`]'s for the rest, extrapolated over the last
//! [`DIIS`] of the whole vector. The weak pairs' doubles are constants.
//!
//! **The macro-loop** ([`Problem::solve`]), from the first-order amplitudes
//! ([`Problem::start`]) and the reference's c:
//!
//! 1. the orthogonal functions, their denominators and the residual's fixed
//!    nodes at c, the amplitudes so far projected on those functions;
//! 2. the amplitudes, to a hundredth of c's last step;
//! 3. `H_eff`'s root nearest c; stop when it is `⟨0|H̄|0⟩`, c stands still
//!    and the residual is zero, each to its tolerance;
//! 4. the next c, extrapolated over the last three.
//!
//! The spaces, the region and F⁰ are the caller's and are not remade when c
//! moves, so a solve has one energy. `notes/solve.md` is the account.

use std::collections::BTreeMap;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::energy::{Amplitudes as ClosedShell, DIIS, Equations as Closed};
use fb_dlpno_ccsd::pairs::Pairs;
use fb_dlpno_mp2::residual::extrapolate;
use rayon::prelude::*;

use crate::basis::{Basis, Family, Kept, Key, Metric};
use crate::effective::{Corrections, Effective, Hamiltonian};
use crate::plan::{Class, Plan};
use crate::reference::Casscf;
use crate::region::Region;
use crate::residual::{Amplitudes, Gathered, Residual, Spent};
use crate::spaces::Spaces;

/// The CI vectors DIIS extrapolates over. c has few parameters, and more
/// vectors would fit their noise.
pub const DIIS_REFERENCES: usize = 3;

/// While c moves by a step, its amplitudes are converged to [`CLOSER`] times
/// that step, at most to this,
const LOOSE: f64 = 1e-3;
const CLOSER: f64 = 1e-2;
/// and in at most this many updates.
const INNER: usize = 30;

/// Where [`Problem::solve`] stops: the residual and the last three of a
/// macro-iteration, all at once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solver {
    /// Whether c is relaxed. If not, the residual's tolerance alone decides.
    pub relax: bool,
    /// The residual's norm ([`Solution::residual`]) is below this,
    pub residual: f64,
    /// `H_eff`'s root is this near `⟨0|H̄|0⟩`, hartree,
    pub energy: f64,
    /// and the norm of c's change to that root is below this.
    pub step: f64,
    /// The most updates at one c, once c stands still or is not relaxed.
    pub max_iterations: usize,
    /// The most macro-iterations.
    pub max_macro: usize,
}

impl Default for Solver {
    /// The dense method's: c relaxed, 1e-10, 1e-10 Eh and 1e-8, 200 updates,
    /// 50 macro-iterations.
    fn default() -> Self {
        Solver {
            relax: true,
            residual: 1e-10,
            energy: 1e-10,
            step: 1e-8,
            max_iterations: 200,
            max_macro: 50,
        }
    }
}

/// The equations of one molecule in one set of spaces: all that does not
/// change with the CI vector or the amplitudes.
#[derive(Debug)]
pub struct Problem<'a> {
    casscf: &'a Casscf,
    closed: &'a Closed,
    spaces: &'a Spaces,
    /// The residual.
    pub residual: Residual<'a>,
    /// `None` without active orbitals.
    effective: Option<Effective>,
    metric: Metric,
    /// F⁰'s active block.
    active_fock: Vec<f64>,
    eta: f64,
}

/// One macro-iteration, hartree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Macro {
    /// `⟨0|H̄|0⟩` at its c, without the corrections.
    pub energy: f64,
    /// `H_eff`'s root.
    pub eigenvalue: f64,
    /// The norm of the root's vector less c.
    pub step: f64,
    /// The updates of the amplitudes.
    pub iterations: usize,
    /// The residual's norm at the end.
    pub residual: f64,
}

/// [`Problem::solve`]'s answer. Its parts belong to one another, converged or
/// not: the Hamiltonian and the residual are those of these amplitudes, at
/// this c.
#[derive(Clone, Debug)]
pub struct Solution {
    /// Whether every tolerance was met.
    pub converged: bool,
    /// The amplitudes, raw.
    pub amplitudes: Amplitudes,
    /// The CI vector, normalised.
    pub ci: Vec<f64>,
    /// `H_eff`. Its [`Hamiltonian::energy`] at `ci` is the energy.
    pub hamiltonian: Hamiltonian,
    /// The orthogonal functions at `ci`.
    pub basis: Basis,
    /// The residual's norm: over the orthogonal functions of the parts, and
    /// in `fb_dlpno_ccsd`'s form over the singles outside the region and the
    /// strong doubles.
    pub residual: f64,
    /// Every update made.
    pub iterations: usize,
    /// The macro-iterations, none if c was not relaxed.
    pub macros: Vec<Macro>,
    /// The residual's evaluations: one more an inner solve than its updates.
    pub evaluations: usize,
    /// What they took.
    pub spent: Spent,
}

/// The amplitudes at one c.
struct AtVector {
    amplitudes: Amplitudes,
    basis: Basis,
    hamiltonian: Hamiltonian,
    residual: f64,
    iterations: usize,
    spent: Spent,
}

impl<'a> Problem<'a> {
    /// The equations over `closed`, which are [`Spaces::equations`] of
    /// `spaces`, and `region`, `None` without active orbitals. `eta` is the
    /// metric's cut.
    ///
    /// # Errors
    ///
    /// [`Residual::new`]'s and [`Effective::new`]'s.
    #[debug_requires(
        eq!(region.is_some(), casscf.space.n_orb() > 0),
        "active orbitals have a region"
    )]
    pub fn new(
        plan: &Plan,
        casscf: &'a Casscf,
        closed: &'a Closed,
        spaces: &'a Spaces,
        region: Option<&'a Region>,
        eta: f64,
    ) -> Result<Problem<'a>> {
        Ok(Problem {
            casscf,
            closed,
            spaces,
            residual: Residual::new(plan, casscf, closed, spaces, region)?,
            effective: region
                .map(|region| Effective::new(plan, casscf, region))
                .transpose()?,
            metric: Metric::new(plan, &casscf.space),
            active_fock: casscf.active_fock(),
            eta,
        })
    }

    /// The first-order amplitudes: the spaces' and those of `pairs`, whose
    /// weak ones stay. No single outside the region has one.
    #[must_use]
    pub fn start(&self, pairs: &Pairs) -> Amplitudes {
        let single = self.closed.bases.single.iter().enumerate();
        let inside = |i: usize| self.spaces.part(Family::Sir, &[i]).is_some();
        let orbitals = &self.casscf.orbitals;
        let parts = self.spaces.parts.iter();
        Amplitudes {
            closed: ClosedShell {
                t1: single
                    .map(|(i, x)| vec![0.0; if inside(i) { 0 } else { x.len() }])
                    .collect(),
                t2: (0..self.closed.strong.len())
                    .map(|p| pairs.amplitudes(orbitals, p))
                    .collect(),
            },
            active: parts.map(|x| x.amplitudes.clone()).collect(),
        }
    }

    /// The amplitudes and the CI vector from `start` and the normalised
    /// `ci`, raw amplitudes of these spaces at any c. More iterations than
    /// `solver`'s leave [`Solution::converged`] false.
    ///
    /// # Errors
    ///
    /// The residual or `H_eff` is not finite, `H_eff`'s root nearest c is
    /// complex, or an eigendecomposition does not converge.
    #[debug_requires(eq!(ci.len(), self.casscf.space.len()), "ci is over the determinants")]
    #[debug_requires(
        eq!(start.active.len(), self.spaces.parts.len()),
        "each part has its arrays"
    )]
    pub fn solve(&self, start: Amplitudes, ci: &[f64], solver: &Solver) -> Result<Solution> {
        let (mut t, mut ci) = (start, ci.to_vec());
        let tight = (solver.residual, solver.max_iterations);
        // One determinant has nothing to relax.
        let moves = solver.relax && ci.len() > 1;
        let (mut tolerance, mut most) = if moves {
            (solver.residual.max(LOOSE), INNER)
        } else {
            tight
        };
        let (mut macros, mut history) = (Vec::new(), Vec::new());
        let (mut iterations, mut evaluations, mut spent) = (0, 0, Spent::default());
        loop {
            let at = self.converge(&ci, &t, tolerance, most)?;
            iterations += at.iterations;
            evaluations += at.iterations + 1;
            spent = spent.and(at.spent);
            let mut converged = at.residual < solver.residual;
            let mut next = None;
            if solver.relax {
                let energy = at.hamiltonian.energy(&ci, Corrections::default());
                let energy = energy.uncorrected();
                let (eigenvalue, root) = at.hamiltonian.root(&ci)?;
                let change = difference(&root, &ci);
                let step = square(&change).sqrt();
                macros.push(Macro {
                    energy,
                    eigenvalue,
                    step,
                    iterations: at.iterations,
                    residual: at.residual,
                });
                converged &= (eigenvalue - energy).abs() < solver.energy && step < solver.step;
                if moves && !converged && macros.len() < solver.max_macro {
                    (tolerance, most) = if step < solver.step {
                        tight
                    } else {
                        ((CLOSER * step).clamp(solver.residual, LOOSE), INNER)
                    };
                    remember(&mut history, DIIS_REFERENCES, (vec![root], vec![change]));
                    next = extrapolate(&mut history).pop();
                }
            }
            let Some(mut new) = next else {
                return Ok(Solution {
                    converged,
                    amplitudes: at.amplitudes,
                    ci,
                    hamiltonian: at.hamiltonian,
                    basis: at.basis,
                    residual: at.residual,
                    iterations,
                    macros,
                    evaluations,
                    spent,
                });
            };
            let norm = square(&new).sqrt();
            new.iter_mut().for_each(|x| *x /= norm);
            (t, ci) = (at.amplitudes, new);
        }
    }

    /// The amplitudes at `ci` from the kept part of `start`, to a residual
    /// below `tolerance` or after `most` updates.
    fn converge(
        &self,
        ci: &[f64],
        start: &Amplitudes,
        tolerance: f64,
        most: usize,
    ) -> Result<AtVector> {
        let parts = &self.spaces.parts;
        let basis = self.metric.basis(ci, &self.active_fock, self.eta)?;
        let point = self.residual.point(ci)?;
        let core = &self.casscf.orbitals.fock_diagonal;
        let d: Vec<Vec<f64>> = parts
            .par_iter()
            .map(|part| part.denominators(&basis, core))
            .collect();
        let of_parts = parts.par_iter().zip(&start.active);
        let mut x: Vec<Vec<f64>> = of_parts
            .map(|(part, t)| basis.project(&part.key, t))
            .collect();
        let mut closed = start.closed.clone();
        let (mut history, mut iterations) = (Vec::new(), 0);
        let mut spent = Spent::default();
        loop {
            let raw = parts.par_iter().zip(&x);
            let t = Amplitudes {
                active: raw.map(|(part, x)| basis.to_raw(&part.key, x)).collect(),
                closed,
            };
            let gathered = self.residual.gather(&t);
            let (r, took) = self.residual.timed(&point, &gathered)?;
            spent = spent.and(took);
            let own = self.residual.orthogonal(&basis, &r);
            let every = r.closed.t1.iter().chain(&r.closed.t2).chain(&own);
            let residual = every.map(|r| square(r)).sum::<f64>().sqrt();
            if !residual.is_finite() {
                return Err(Error::numerical(format!(
                    "the residual is not finite after {iterations} updates"
                )));
            }
            if residual < tolerance || iterations == most {
                return Ok(AtVector {
                    hamiltonian: self.hamiltonian(&gathered)?,
                    amplitudes: t,
                    basis,
                    residual,
                    iterations,
                    spent,
                });
            }

            let updated = self.closed.updated(&t.closed, &r.closed);
            let mut steps: Vec<Vec<f64>> = self
                .unknowns(&updated)
                .zip(self.unknowns(&t.closed))
                .map(|(new, old)| difference(new, old))
                .collect();
            let mut new: Vec<Vec<f64>> = self.unknowns(&updated).cloned().collect();
            for ((x, r), d) in x.iter().zip(&own).zip(&d) {
                let step: Vec<f64> = r.iter().zip(d).map(|(r, d)| -r / d).collect();
                new.push(x.iter().zip(&step).map(|(x, y)| x + y).collect());
                steps.push(step);
            }
            remember(&mut history, DIIS, (new, steps));
            let mut new = extrapolate(&mut history).into_iter();
            closed = t.closed;
            let doubles = closed.t2.iter_mut().zip(&self.closed.strong);
            let doubles = doubles.filter(|(_, strong)| **strong).map(|(t, _)| t);
            for t in closed.t1.iter_mut().chain(doubles) {
                *t = new.next().expect("the unknowns first");
            }
            x = new.collect();
            iterations += 1;
        }
    }

    /// The closed-shell part's unknowns: the singles and the strong doubles.
    fn unknowns<'t>(&'t self, t: &'t ClosedShell) -> impl Iterator<Item = &'t Vec<f64>> {
        let doubles = t.t2.iter().zip(&self.closed.strong);
        t.t1.iter()
            .chain(doubles.filter(|(_, strong)| **strong).map(|(t, _)| t))
    }

    fn hamiltonian(&self, t: &Gathered) -> Result<Hamiltonian> {
        let e_ccsd = self.closed.energy(&t.closed);
        match &self.effective {
            Some(effective) => effective.at(&t.region, e_ccsd),
            None => Ok(Hamiltonian {
                e_ref: self.casscf.energy,
                e_ccsd,
                active: vec![0.0],
            }),
        }
    }

    /// The functions `basis` keeps by class, one an unknown: the parts', the
    /// strong pairs' and the singles outside the region.
    #[must_use]
    pub fn kept(&self, basis: &Basis) -> BTreeMap<Class, Kept> {
        let bases = &self.closed.bases;
        let pairs = bases.pairs.iter().zip(&bases.pair).zip(&self.closed.strong);
        let pairs = pairs
            .filter(|(_, strong)| **strong)
            .map(|((pair, space), _)| Key::new(Family::Sijrs, pair, space.len()));
        let parts = self.spaces.parts.iter().map(|part| part.key);
        let keys: Vec<Key> = parts.chain(pairs).collect();
        let mut out = basis.kept(&keys);
        for (i, space) in bases.single.iter().enumerate() {
            if self.spaces.part(Family::Sir, &[i]).is_none() {
                out.entry(Class::Ia).or_default().count += space.len();
            }
        }
        out
    }
}

/// `history` with `next`, of its last `most`.
fn remember<T>(history: &mut Vec<T>, most: usize, next: T) {
    history.push(next);
    if history.len() > most {
        history.remove(0);
    }
}

fn difference(x: &[f64], y: &[f64]) -> Vec<f64> {
    x.iter().zip(y).map(|(x, y)| x - y).collect()
}

fn square(x: &[f64]) -> f64 {
    x.iter().map(|x| x * x).sum()
}
