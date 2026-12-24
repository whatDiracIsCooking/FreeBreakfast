//! The nuclear gradient of the DLPNO-CCSD correlation energy at frozen
//! choices (#6227).
//!
//! - [`gradient`]: the whole, from a molecule and its thresholds;
//!   [`frozen_gradient`] at choices already captured.
//! - [`Choices`]: everything discrete of one run, the kept pairs' and the
//!   dropped ones', and the frozen energy they define,
//!   `E_CCSD + E_weak + ΔE_PNO + ΔE_crude`.
//! - [`geometry_gradient`]: from the adjoints of an energy's orbitals, AO
//!   Fock matrix and integrals to its derivative with the orbitals relaxed,
//!   by `../mp2_gradient`'s `explicit_gradient`, `relax` and `fock_gradient`.
//!
//! `../README.md`, "The CCSD gradient", is the method, `notes/gradient.md`
//! the account.

use std::time::Instant;

use fb_core::error_handling::Result;
use fb_dlpno_ccsd::linalg::add;
use fb_dlpno_ccsd::pairs::{Pairs, classify};
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_mp2::energy::{self, Orbitals};
use fb_dlpno_mp2::molecules::{Golden, TestMolecule};
use fb_dlpno_mp2_gradient::explicit::{ExplicitGradient, explicit_gradient};
use fb_dlpno_mp2_gradient::fock_gradient::fock_gradient;
use fb_dlpno_mp2_gradient::frozen::{self as mp2, Integrals, OrbitalInputs, ao_fock};
use fb_dlpno_mp2_gradient::gradient::{relax, scf};
use fb_dlpno_mp2_gradient::orbitals::FrozenAdjoint;
use fb_integrals_host::s_overlap_gradient::overlap_gradient;

use crate::crude::{self, CrudePass, crude_adjoint};
use crate::frozen::{Frozen, SOLVER, frozen_energy, orbital_stage, pair_stage};
use crate::lambda;
use crate::orbitals::orbitals_adjoint;
use crate::pairs::{PairDiagnostics, Response, pairs_adjoint};

/// Everything discrete of one `dlpno_ccsd` run.
#[derive(Clone, Debug)]
pub struct Choices {
    /// The strong and the weak pairs', over the fine maps.
    pub kept: Frozen,
    /// The dropped pairs', over the crude ones.
    pub dropped: mp2::Frozen,
}

impl Choices {
    /// The choices `dlpno_ccsd(molecule, thresholds)` makes.
    ///
    /// # Errors
    ///
    /// As `fb_dlpno_ccsd::energy::dlpno_ccsd`'s, but the amplitudes'.
    pub fn capture(molecule: &TestMolecule, thresholds: &CcsdThresholds) -> Result<Choices> {
        let orbitals = energy::orbitals(molecule)?;
        let pairs = classify(&orbitals, thresholds)?;
        Choices::of(&orbitals, &pairs, thresholds)
    }

    /// The same from the pairs [`classify`] has made of `orbitals` at
    /// `thresholds`.
    ///
    /// # Errors
    ///
    /// As [`Frozen::of`] and [`crude::choices`].
    pub fn of(orbitals: &Orbitals, pairs: &Pairs, thresholds: &CcsdThresholds) -> Result<Choices> {
        Ok(Choices {
            kept: Frozen::of(orbitals, pairs, thresholds)?,
            dropped: crude::choices(orbitals, pairs, thresholds)?,
        })
    }

    /// The frozen energy `E_CCSD + E_weak + ΔE_PNO + ΔE_crude`, hartree, the
    /// amplitudes to [`SOLVER`]: what the gradient is the derivative of.
    ///
    /// # Errors
    ///
    /// As [`frozen_energy`] and [`crude::crude_energy`].
    pub fn energy(&self, integrals: &Integrals, orbitals: &OrbitalInputs<'_>) -> Result<f64> {
        Ok(frozen_energy(&self.kept, integrals, orbitals, &SOLVER)?
            + crude::crude_energy(&self.dropped, integrals, orbitals)?)
    }
}

/// The gradient of the frozen correlation energy and what it is made of. The
/// SCF energy's own is not in it.
#[derive(Clone, Debug)]
pub struct Gradient {
    /// The energy.
    pub energy: Energy,
    /// `dE/dx`, the sum of [`GeometryGradient::terms`], `3 N` numbers in
    /// hartree per bohr, atom A's axis k at `3 A + k`.
    pub total: Vec<f64>,
    /// The terms by name, and the z-vector equation's Fock builds.
    pub geometry: GeometryGradient,
    /// The amplitudes' updates.
    pub amplitude_iterations: usize,
    /// The multipliers' updates.
    pub lambda_iterations: usize,
    /// One per kept pair, in the order of `Frozen::mp2.pairs`.
    pub diagnostics: Vec<PairDiagnostics>,
    /// The largest asymmetry of a dropped pair's domain,
    /// [`CrudePass::asymmetry`].
    pub crude_asymmetry: f64,
    /// The wall time of each stage, seconds, in the order they ran; the
    /// first [`ENERGY_STAGES`] are the frozen energy's but `ΔE_crude`'s,
    /// whose own is in "dropped pairs" with its adjoint's.
    pub seconds: Vec<(&'static str, f64)>,
}

/// The stages of [`Gradient::seconds`] that are `E_CCSD + E_weak + ΔE_PNO`.
pub const ENERGY_STAGES: usize = 3;

/// The frozen energy's parts, hartree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Energy {
    /// `E_CCSD`, the strong pairs'.
    pub strong: f64,
    /// `E_weak`.
    pub weak: f64,
    /// `ΔE_PNO`, the strong pairs'.
    pub pno: f64,
    /// `ΔE_crude`, the dropped pairs'.
    pub crude: f64,
}

impl Energy {
    /// The frozen energy.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.strong + self.weak + self.pno + self.crude
    }
}

/// The smallest `n_a − n_x` across the frozen cuts, infinite where nothing
/// is dropped.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gaps {
    /// Over the pairs' PNOs.
    pub pair: f64,
    /// Over the singles spaces.
    pub single: f64,
}

impl Gradient {
    /// The smallest gaps, what the orbitals' responses divide by.
    #[must_use]
    pub fn gaps(&self) -> Gaps {
        let all = self.diagnostics.iter();
        let singles = all.clone().filter_map(|d| d.single);
        Gaps {
            pair: all
                .map(|d| d.pair.occupation_gap)
                .fold(f64::INFINITY, f64::min),
            single: singles
                .map(|s| s.occupation_gap)
                .fold(f64::INFINITY, f64::min),
        }
    }
}

/// The nuclear gradient of `molecule`'s DLPNO-CCSD correlation energy at
/// `thresholds`, every choice they make frozen at this geometry: the
/// derivative of `E_CCSD + E_weak + ΔE_PNO + ΔE_crude`, the orbitals relaxed.
/// `ΔE_DIP` and the SCF energy are left out. The orbitals are the energy's
/// own, the DF-RHF [`Choices::capture`] converged.
///
/// # Errors
///
/// As [`Choices::capture`] and [`frozen_gradient`].
pub fn gradient(molecule: &TestMolecule, thresholds: &CcsdThresholds) -> Result<Gradient> {
    let choices = Choices::capture(molecule, thresholds)?;
    let reference = &choices.kept.mp2.reference;
    frozen_gradient(molecule, &choices, reference, Response::default())
}

/// [`gradient`] at choices captured at `molecule`'s geometry, from the
/// orbitals of `reference`, any converged DF-RHF there: the error is linear
/// in how far it is from self-consistency. With anything of `response` off
/// it is no energy's derivative. With `choices.dropped.pairs` emptied it is
/// that of the energy without `ΔE_crude`.
///
/// # Errors
///
/// As the stages, `lambda::solve`, their adjoints and [`geometry_gradient`].
pub fn frozen_gradient(
    molecule: &TestMolecule,
    choices: &Choices,
    reference: &Golden,
    response: Response,
) -> Result<Gradient> {
    let Choices { kept, dropped } = choices;
    let origin = kept.mp2.origin;
    let mut clock = Clock::start();
    let integrals = Integrals::new(molecule.basis()?, molecule.aux_basis()?, origin);
    let f_ao = ao_fock(reference);
    let orbitals = OrbitalInputs {
        c_core: &reference.c[..reference.nao * reference.n_frozen],
        c_val: reference.valence(),
        f_ao: &f_ao,
    };
    clock.lap("integrals");
    let stage = orbital_stage(kept, &integrals, &orbitals)?;
    let inputs = &stage.mp2.inputs;
    clock.lap("orbital stage");
    let pairs = pair_stage(kept, inputs, &stage.like, &SOLVER)?;
    clock.lap("pair stage");

    let multipliers = lambda::solve(
        &pairs.equations,
        &pairs.solution.amplitudes,
        lambda::RESIDUAL,
        lambda::MAX_ITERATIONS,
    )?;
    clock.lap("multipliers");
    let reverse = pairs_adjoint(kept, inputs, &stage.like, &pairs, &multipliers, response)?;
    let mut energy = Energy {
        strong: pairs.e_strong,
        weak: pairs.e_weak,
        pno: pairs.delta_e_pno,
        crude: 0.0,
    };
    let amplitude_iterations = pairs.solution.iterations;
    let lambda_iterations = multipliers.iterations;
    drop((pairs, multipliers));
    clock.lap("pair stage backwards");
    let mut adjoint = orbitals_adjoint(
        kept,
        &integrals,
        &orbitals,
        &stage,
        reverse.source,
        reverse.paos,
        &reverse.fock,
    )?;
    drop(stage);
    clock.lap("orbital stage backwards");
    let CrudePass {
        energy: crude,
        adjoint: of_crude,
        asymmetry: crude_asymmetry,
    } = crude_adjoint(dropped, &integrals, &orbitals)?;
    energy.crude = crude;
    accumulate(&mut adjoint, &of_crude);
    drop(of_crude);
    clock.lap("dropped pairs");

    let geometry = geometry_gradient(molecule, reference, &integrals, origin, &adjoint)?;
    let mut seconds = clock.laps;
    seconds.extend(&geometry.seconds);
    Ok(Gradient {
        energy,
        total: geometry.total(),
        geometry,
        amplitude_iterations,
        lambda_iterations,
        diagnostics: reverse.diagnostics,
        crude_asymmetry,
        seconds,
    })
}

/// `x += y`.
fn accumulate(x: &mut FrozenAdjoint, y: &FrozenAdjoint) {
    add(&mut x.c_core, 1.0, &y.c_core);
    add(&mut x.c_val, 1.0, &y.c_val);
    add(&mut x.f_ao, 1.0, &y.f_ao);
    add(&mut x.overlap, 1.0, &y.overlap);
    add(&mut x.dipoles, 1.0, &y.dipoles);
    add(&mut x.gamma, 1.0, &y.gamma);
    add(&mut x.metric, 1.0, &y.metric);
}

/// An energy's derivative, term by term, each `3 N` numbers in hartree per
/// bohr, atom A's axis k at `3 A + k`.
#[derive(Clone, Debug)]
pub struct GeometryGradient {
    /// The integrals' derivatives at fixed orbitals and AO Fock matrix.
    pub explicit: ExplicitGradient,
    /// `⟨F̄_ao, F^(x)⟩`: the Fock matrix's derivative at a fixed density.
    pub fock: Vec<f64>,
    /// The same contraction with the core-valence and the z-vector
    /// densities, `mp2_gradient::gradient::Relaxed::fock_response`.
    pub response: Vec<f64>,
    /// The energy-weighted density with the overlap's derivative.
    pub energy_weighted: Vec<f64>,
    /// The z-vector equation's Fock builds.
    pub iterations: usize,
    /// The wall time of each stage, seconds, in the order they ran.
    pub seconds: Vec<(&'static str, f64)>,
}

impl GeometryGradient {
    /// Every term, by name.
    #[must_use]
    pub fn terms(&self) -> Vec<(&'static str, &[f64])> {
        let mut terms = self.explicit.terms().to_vec();
        terms.push(("Fock", &self.fock));
        terms.push(("orbital response", &self.response));
        terms.push(("energy-weighted", &self.energy_weighted));
        terms
    }

    /// Their sum.
    #[must_use]
    pub fn total(&self) -> Vec<f64> {
        let terms = self.terms();
        (0..self.fock.len())
            .map(|x| terms.iter().map(|(_, term)| term[x]).sum())
            .collect()
    }
}

/// The nuclear derivative of an energy whose adjoints at `integrals` and at
/// `reference`'s orbitals and Fock matrix are `adjoint`, the orbitals
/// relaxed. `reference` is a converged DF-RHF of `molecule`, the error linear
/// in how far it is from self-consistency, and `origin` the dipoles'. The
/// energy is one that a rotation inside the core or inside the valence leaves
/// alone.
///
/// # Errors
///
/// As `mp2_gradient::gradient`'s `scf` and `relax`.
pub fn geometry_gradient(
    molecule: &TestMolecule,
    reference: &Golden,
    integrals: &Integrals,
    origin: [f64; 3],
    adjoint: &FrozenAdjoint,
) -> Result<GeometryGradient> {
    let mut clock = Clock::start();
    let explicit = explicit_gradient(integrals, origin, adjoint);
    clock.lap("integral derivatives");
    let scf = scf(molecule, reference)?;
    let c_bar = [&adjoint.c_core[..], &adjoint.c_val].concat();
    let relaxed = relax(
        &scf,
        &integrals.overlap,
        reference.n_frozen,
        &c_bar,
        &adjoint.f_ao,
    )?;
    clock.lap("orbital response");
    let fock = fock_gradient(molecule, &scf.density, &adjoint.f_ao)?;
    let response = fock_gradient(molecule, &scf.density, &relaxed.fock_response)?;
    let energy_weighted = overlap_gradient(&integrals.basis, &relaxed.overlap);
    clock.lap("Fock derivatives");
    Ok(GeometryGradient {
        explicit,
        fock,
        response,
        energy_weighted,
        iterations: relaxed.iterations,
        seconds: clock.laps,
    })
}

/// The wall time of each stage.
struct Clock {
    last: Instant,
    laps: Vec<(&'static str, f64)>,
}

impl Clock {
    fn start() -> Clock {
        Clock {
            last: Instant::now(),
            laps: Vec::new(),
        }
    }

    fn lap(&mut self, stage: &'static str) {
        let now = Instant::now();
        let seconds = now.duration_since(self.last).as_secs_f64();
        self.laps.push((stage, seconds));
        self.last = now;
    }
}
