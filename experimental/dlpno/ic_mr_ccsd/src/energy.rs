//! The pipeline end to end (#6327).
//!
//! 1. [`Casscf::new`]: the LMOs, the PAOs and F⁰ of the reference;
//! 2. [`choose`], all that the thresholds choose ([`Choice`]): the pairs'
//!    classes and PNOs, the first order and with it the region, the natural
//!    orbitals of the active classes;
//! 3. [`Choice::converge`]: every pair's integrals, the amplitudes and the
//!    relaxed CI vector;
//! 4. the energy, its corrections, and what a table needs of the run,
//!    [`Energy`].
//!
//! [`dlpno_ic_mr_ccsd`] is all of it, [`correlate`] steps 2 to 4, and
//! [`Converged`] the energy with the state it ends in. Energies are in
//! hartree. `notes/energy.md` is the account.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use fb_basis::molecule::Molecule;
use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::energy::Equations;
use fb_dlpno_ccsd::pairs::{Pairs, classify};
use fb_dlpno_ccsd::pno_integrals::Space as Virtuals;
use fb_dlpno_ccsd::transform_vv::transform_vv;

use crate::basis::{Family, Kept, Metric};
use crate::effective::{self, Corrections};
use crate::first_order::FirstOrder;
use crate::goldens::Reference;
use crate::plan::{Class, Plan, committed};
use crate::reference::Casscf;
use crate::region::{Region, Regions};
use crate::solve::{Macro, Problem, Solution, Solver};
use crate::spaces::Spaces;
use crate::thresholds::MrThresholds;

/// The sizes of the spaces of one kind.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sizes {
    /// The spaces.
    pub count: usize,
    /// Their mean number of orbitals.
    pub mean: f64,
    /// The fewest,
    pub least: usize,
    /// and the most.
    pub most: usize,
}

impl Sizes {
    fn of<'a>(spaces: impl Iterator<Item = &'a Virtuals>) -> Sizes {
        let sizes: Vec<usize> = spaces.map(Virtuals::len).collect();
        Sizes {
            count: sizes.len(),
            mean: sizes.iter().sum::<usize>() as f64 / sizes.len().max(1) as f64,
            least: sizes.iter().copied().min().unwrap_or(0),
            most: sizes.iter().copied().max().unwrap_or(0),
        }
    }
}

/// How many there are of everything that a threshold cuts.
#[derive(Clone, Debug, Default)]
pub struct Counts {
    /// The LMOs.
    pub lmos: usize,
    /// The pairs of LMOs with a CCSD residual,
    pub strong: usize,
    /// those with SC-LMP2 amplitudes,
    pub weak: usize,
    /// those the crude pass dropped,
    pub dropped: usize,
    /// and those the dipole estimate left out.
    pub prescreened: usize,
    /// The region's virtual orbitals `n_R`, zero without a region,
    pub region_virtuals: usize,
    /// and its fitting functions.
    pub region_aux: usize,
    /// The spaces by their names in `crate::spaces`: `PNO(ij)` of the strong
    /// pairs, `PNO(ij), weak`, `V(i)` of every LMO, in the region or not,
    /// `V(A)`, `V(ij)`, `W(i)` and `W(A)`.
    pub spaces: BTreeMap<&'static str, Sizes>,
    /// The orthogonal functions by class, at the final CI vector, and the
    /// metric's eigenvalues on both sides of its cut.
    pub kept: BTreeMap<Class, Kept>,
}

/// The bytes of what is held through the iterations, each a stored
/// quantity's elements at 8 bytes, but for the last.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Storage {
    /// The fine pass's `(i μ̃|K)` slabs.
    pub half: usize,
    /// `(μ̃ ν̃|K)`, dropped before the iterations.
    pub pao_pairs: usize,
    /// `(i j|K)`, dropped with it.
    pub lmo_pairs: usize,
    /// Every pair's fitted blocks, the LMOs' in their singles spaces among
    /// them, with their metric factors.
    pub blocks: usize,
    /// The overlaps between the closed-shell part's spaces.
    pub overlaps: usize,
    /// The amplitudes of the closed-shell part,
    pub closed: usize,
    /// and of the active one, raw.
    pub active: usize,
    /// The region's `B`.
    pub region: usize,
    /// The overlaps of the active part's spaces with the region's orbitals.
    pub region_overlaps: usize,
    /// The active part's arrays without an amplitude in them.
    pub fixed: usize,
    /// The most that the active part's program held at once, those arrays
    /// and its working space in it.
    pub peak: usize,
}

/// Each stage's wall time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Timings {
    /// [`Casscf::new`]: F⁰, the LMOs, the PAOs, the differential overlaps.
    /// Zero from [`correlate`].
    pub reference: Duration,
    /// Both SC-LMP2 passes.
    pub pairs: Duration,
    /// The first-order energies of every LMO near the active space.
    pub first_order: Duration,
    /// The natural orbitals of the active classes.
    pub spaces: Duration,
    /// The region's integrals.
    pub region: Duration,
    /// `(μ̃ ν̃|K)` and `(i j|K)`.
    pub transform: Duration,
    /// The pairs' blocks, the singles spaces, the overlaps.
    pub blocks: Duration,
    /// The active part's programs.
    pub programs: Duration,
    /// Every iteration,
    pub iterations: Duration,
    /// the closed-shell part of the residual in it,
    pub closed: Duration,
    /// and the active part.
    pub active: Duration,
}

impl Timings {
    /// The stages' sum.
    #[must_use]
    pub fn total(&self) -> Duration {
        self.reference
            + self.pairs
            + self.first_order
            + self.spaces
            + self.region
            + self.transform
            + self.blocks
            + self.programs
            + self.iterations
    }
}

/// The energy and what a table needs of the run.
#[derive(Clone, Debug)]
pub struct Energy {
    /// The energy's parts, and each correction: `total()` is the energy and
    /// `correlation()` that less `⟨0|H|0⟩`. Its `ΔE_PNO` is the sum of
    /// [`Energy::delta_e_pno`].
    pub parts: effective::Energy,
    /// `ΔE_PNO` by class, `Sijrs` the strong pairs'.
    pub delta_e_pno: BTreeMap<Class, f64>,
    /// The first-order energies by class, over the domains and so without
    /// `ΔE_PNO`: `Sijrs`' over every pair, SC-LMP2's or its estimate; the
    /// others' within the region, what is outside being `ΔE_active`.
    pub first_order: BTreeMap<Class, f64>,
    /// The LMOs of the region, sorted.
    pub region: Vec<usize>,
    /// The counts.
    pub counts: Counts,
    /// `|⟨c|c⁰⟩|`, the final CI vector and the reference's.
    pub overlap: f64,
    /// The updates of the amplitudes.
    pub iterations: usize,
    /// The residual's evaluations, by which [`Timings::closed`] and
    /// [`Timings::active`] are to be divided.
    pub evaluations: usize,
    /// The macro-iterations.
    pub macros: Vec<Macro>,
    /// The residual's norm at the end.
    pub residual: f64,
    /// Each stage's wall time.
    pub timings: Timings,
    /// What it held.
    pub storage: Storage,
}

impl Energy {
    /// `E(first order)`: every class and `ΔE_active`.
    #[must_use]
    pub fn first_order_sum(&self) -> f64 {
        self.first_order.values().sum::<f64>() + self.parts.corrections.delta_e_active
    }
}

/// All that the thresholds choose of one molecule. A caller may change it
/// before [`Choice::converge`], to hold a choice fixed along a curve; the
/// fields must go on belonging to one another.
#[derive(Clone, Debug)]
pub struct Choice {
    /// The pairs' classes and the closed-shell part's PNOs.
    pub pairs: Pairs,
    /// The first order: the region's LMOs, `ΔE_active`, and the amplitudes in
    /// the domains.
    pub first: FirstOrder,
    /// The active classes' natural orbitals.
    pub spaces: Spaces,
    /// The region's orbitals and integrals, `None` without active orbitals.
    pub region: Option<Region>,
    /// What making it took.
    pub timings: Timings,
}

/// The energy and the state it ends in.
#[derive(Clone, Debug)]
pub struct Converged {
    /// The energy.
    pub energy: Energy,
    /// What the thresholds chose.
    pub choice: Choice,
    /// The closed-shell part's equations in those spaces.
    pub equations: Equations,
    /// The amplitudes, the CI vector and `H_eff`.
    pub solution: Solution,
}

/// The icMRCCSD energy of `case`'s state, c relaxed, at `thresholds`.
///
/// # Errors
///
/// [`Casscf::new`]'s and [`choose`]'s, and [`Choice::converge`]'s.
pub fn dlpno_ic_mr_ccsd(case: &Reference, thresholds: &MrThresholds) -> Result<Energy> {
    let plan = committed()?;
    let start = Instant::now();
    let casscf = Casscf::new(case)?;
    let reference = start.elapsed();
    let mut energy = correlate(&plan, &casscf, &case.molecule.molecule, thresholds)?;
    energy.timings.reference = reference;
    Ok(energy)
}

/// [`dlpno_ic_mr_ccsd`] over a reference already in local orbitals, which no
/// threshold enters, so a sweep makes them once. `molecule` is `casscf`'s.
///
/// # Errors
///
/// [`choose`]'s and [`Choice::converge`]'s.
pub fn correlate(
    plan: &Plan,
    casscf: &Casscf,
    molecule: &Molecule,
    thresholds: &MrThresholds,
) -> Result<Energy> {
    let choice = choose(plan, casscf, molecule, thresholds)?;
    Ok(choice.converge(plan, casscf, thresholds)?.energy)
}

/// The wall time since the last call, or since `clock` was made.
fn lap(clock: &mut Instant) -> Duration {
    std::mem::replace(clock, Instant::now()).elapsed()
}

/// What `thresholds` choose of `casscf`, whose molecule is `molecule`.
///
/// # Errors
///
/// Thresholds that leave an orbital without a domain or the region without an
/// LMO, an eigendecomposition that does not converge, or a metric block that
/// is not positive definite.
pub fn choose(
    plan: &Plan,
    casscf: &Casscf,
    molecule: &Molecule,
    thresholds: &MrThresholds,
) -> Result<Choice> {
    let (orbitals, ccsd) = (&casscf.orbitals, &thresholds.ccsd);
    let (mut clock, mut timings) = (Instant::now(), Timings::default());
    let pairs = classify(orbitals, ccsd)?;
    timings.pairs = lap(&mut clock);

    let metric = Metric::new(plan, &casscf.space);
    let basis = metric.basis(&casscf.ci, &casscf.active_fock(), thresholds.eta)?;
    let regions = Regions::new(casscf, molecule, &ccsd.mp2)?;
    let first = FirstOrder::new(plan, &regions, &basis, thresholds)?;
    timings.first_order = lap(&mut clock);
    let spaces = Spaces::new(orbitals, &pairs, &basis, &first, ccsd)?;
    timings.spaces = lap(&mut clock);
    let active = casscf.space.n_orb() > 0;
    let region = active.then(|| regions.region(&first.region)).transpose()?;
    timings.region = lap(&mut clock);
    Ok(Choice {
        pairs,
        first,
        spaces,
        region,
        timings,
    })
}

impl Choice {
    /// The amplitudes and the CI vector of `casscf`, which this is a choice
    /// for, at [`Solver::default`]'s tolerances. Of `thresholds` the cutoffs
    /// of the singles spaces outside the region and of `F_ij`, and the
    /// metric's are read.
    ///
    /// # Errors
    ///
    /// [`Error::max_iterations_exceeded`] when the solve does not converge;
    /// [`Problem::solve`]'s and [`Spaces::equations`]'.
    pub fn converge(
        self,
        plan: &Plan,
        casscf: &Casscf,
        thresholds: &MrThresholds,
    ) -> Result<Converged> {
        let orbitals = &casscf.orbitals;
        let (mut clock, mut timings) = (Instant::now(), self.timings);
        let like = transform_vv(orbitals, &self.pairs.domains);
        timings.transform = lap(&mut clock);
        let slabs = self.pairs.transformed.slabs.iter();
        let mut storage = Storage {
            half: bytes(slabs.map(|x| x.values.len())),
            pao_pairs: bytes([like.pao.stored()]),
            lmo_pairs: bytes([like.lmo.stored()]),
            region: bytes(self.region.iter().map(|x| x.b.len())),
            ..Storage::default()
        };
        let equations = self
            .spaces
            .equations(orbitals, &self.pairs, &like, &thresholds.ccsd)?;
        drop(like);
        timings.blocks = lap(&mut clock);
        let region = self.region.as_ref();
        let problem = Problem::new(
            plan,
            casscf,
            &equations,
            &self.spaces,
            region,
            thresholds.eta,
        )?;
        timings.programs = lap(&mut clock);
        let start = problem.start(&self.pairs);
        let solution = problem.solve(start, &casscf.ci, &Solver::default())?;
        timings.iterations = lap(&mut clock);
        (timings.closed, timings.active) = (solution.spent.closed, solution.spent.active);
        if !solution.converged {
            return Err(Error::max_iterations_exceeded(format!(
                "the icMRCCSD residual is {:e} after {} updates in {} macro-iterations, the last \
                 of which moved the CI vector by {:e}",
                solution.residual,
                solution.iterations,
                solution.macros.len(),
                solution.macros.last().map_or(0.0, |x| x.step),
            )));
        }

        [storage.region_overlaps, storage.fixed] = problem.residual.stored();
        storage.peak = solution.spent.peak;
        let blocks = equations.pairs.iter().chain(&equations.singles);
        storage.blocks = bytes(blocks.flat_map(|(x, _)| x.stored()));
        let between = equations.between_singles.iter().flatten().map(Vec::len);
        storage.overlaps = bytes(between.chain([equations.bases.stored()]));
        let t = &solution.amplitudes;
        storage.closed = bytes(t.closed.t1.iter().chain(&t.closed.t2).map(Vec::len));
        storage.active = bytes(t.active.iter().flatten().map(Vec::len));

        let counts = Counts {
            kept: problem.kept(&solution.basis),
            ..self.counts(&equations)
        };
        let mut delta_e_pno = self.spaces.delta_e_pno.clone();
        delta_e_pno.insert(Class::Sijrs, self.pairs.delta_e_pno());
        let corrections = Corrections {
            delta_e_pno: delta_e_pno.values().sum(),
            delta_e_active: self.first.delta_e_active,
            ..Corrections::of_pairs(&self.pairs)
        };
        let mut first_order = self.first.energies();
        let kept = self.pairs.states.iter().map(|x| x.pno.energy_pao);
        first_order.insert(
            Class::Sijrs,
            kept.sum::<f64>() + corrections.delta_e_crude + corrections.delta_e_dip,
        );
        let overlap: f64 = (solution.ci.iter().zip(&casscf.ci))
            .map(|(x, y)| x * y)
            .sum();
        let energy = Energy {
            parts: solution.hamiltonian.energy(&solution.ci, corrections),
            delta_e_pno,
            first_order,
            region: self.first.region.clone(),
            counts,
            overlap: overlap.abs(),
            iterations: solution.iterations,
            evaluations: solution.evaluations,
            macros: solution.macros.clone(),
            residual: solution.residual,
            timings,
            storage,
        };
        Ok(Converged {
            energy,
            choice: self,
            equations,
            solution,
        })
    }

    /// All of [`Counts`] but the kept functions.
    fn counts(&self, equations: &Equations) -> Counts {
        let bases = &equations.bases;
        let pairs = |strong: bool| {
            let of = bases.pair.iter().zip(&equations.strong);
            Sizes::of(of.filter(move |x| *x.1 == strong).map(|x| x.0))
        };
        let of = |family: Family| {
            let parts = self.spaces.parts.iter();
            let parts = parts.filter(move |x| x.key.family() == family);
            Sizes::of(parts.map(|x| &x.virtuals))
        };
        let strong = self.pairs.n_strong();
        let region = self.region.as_ref();
        Counts {
            lmos: bases.n_lmo,
            strong,
            weak: self.pairs.strong.len() - strong,
            dropped: self.pairs.dropped.len(),
            prescreened: self.pairs.prescreened.len(),
            region_virtuals: region.map_or(0, |x| x.virtuals.len()),
            region_aux: region.map_or(0, Region::naux),
            spaces: BTreeMap::from([
                ("PNO(ij)", pairs(true)),
                ("PNO(ij), weak", pairs(false)),
                ("V(i)", Sizes::of(bases.single.iter())),
                ("V(A)", of(Family::Sr)),
                ("V(ij)", of(Family::Sijr)),
                ("W(i)", of(Family::Srsi)),
                ("W(A)", of(Family::Srs)),
            ]),
            kept: BTreeMap::new(),
        }
    }
}

/// The bytes of arrays of `elements` numbers.
fn bytes(elements: impl IntoIterator<Item = usize>) -> usize {
    size_of::<f64>() * elements.into_iter().sum::<usize>()
}
