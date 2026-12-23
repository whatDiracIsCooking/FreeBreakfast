//! One TBF on one adiabatic state over [`SaCasscf`]: `fb_aims`' [`Tbf`]
//! stepped by velocity Verlet, each step's CASSCF warm from the last
//! (README, "One TBF").
//!
//! [`begin`] places the TBF with a cold call and [`advance`] takes one
//! step; each returns the [`Record`] the binary prints and the test reads.
//! [`momentum`] is the seeded start. Atomic units.

use std::time::{Duration, Instant};

use fb_aims::trajectory::{self, Tbf};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::Converged;
use crate::electronic::SaCasscf;

/// One point of the trajectory: what the binary prints per step.
#[derive(Clone, Debug)]
pub struct Record {
    /// `E_I`, hartree.
    pub potential: f64,
    /// `Σ_k P_k² / 2m_k`, hartree.
    pub kinetic: f64,
    /// The CASSCF's macro iterations at this point.
    pub iterations: usize,
    /// The point's wall time: the call, the step's arithmetic included.
    pub wall: Duration,
    /// `U_JJ = ⟨φ_J(R_n)|φ_J(R_{n+1})⟩` for each state, sign-fixed (so
    /// positive); empty at [`begin`]'s point, which has no previous one.
    pub overlap: Vec<f64>,
}

impl Record {
    /// The classical energy, `kinetic + potential`.
    pub fn total(&self) -> f64 {
        self.kinetic + self.potential
    }

    fn of(tbf: &Tbf<Converged>, backend: &SaCasscf, began: Instant) -> Self {
        let potential = tbf.potential();
        let overlap = tbf
            .point()
            .overlap
            .as_ref()
            .map(|u| u.iter().enumerate().map(|(j, row)| row[j]).collect())
            .unwrap_or_default();
        Self {
            potential,
            kinetic: tbf.energy() - potential,
            iterations: backend.iterations().expect("the backend returned a point"),
            wall: began.elapsed(),
            overlap,
        }
    }
}

/// A momentum of kinetic energy `kinetic` (hartree) for coordinate masses
/// `masses` (3 per atom), from `seed`: `P_k = √m_k u_k` with `u_k` uniform
/// in `[−1, 1]`, each atom's share of the total momentum removed (no
/// centre-of-mass drift), then scaled to `kinetic`.
///
/// # Panics
///
/// If `masses` is not 3 per atom, or `kinetic` is negative.
pub fn momentum(masses: &[f64], kinetic: f64, seed: u64) -> Vec<f64> {
    assert!(masses.len().is_multiple_of(3), "{} masses", masses.len());
    assert!(kinetic >= 0.0, "kinetic {kinetic:e}");
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut p: Vec<f64> = masses
        .iter()
        .map(|m| m.sqrt() * rng.random_range(-1.0..=1.0))
        .collect();
    let total_mass: f64 = masses.iter().step_by(3).sum();
    for axis in 0..3 {
        let drift: f64 = p.iter().skip(axis).step_by(3).sum::<f64>() / total_mass;
        for k in (axis..p.len()).step_by(3) {
            p[k] -= masses[k] * drift;
        }
    }
    let now: f64 = p.iter().zip(masses).map(|(p, m)| p * p / (2.0 * m)).sum();
    let scale = (kinetic / now).sqrt();
    p.iter_mut().for_each(|x| *x *= scale);
    p
}

/// The TBF at `gaussian`'s centre on `state`, from a cold CASSCF (the RHF
/// start), and its first record. `masses` is one per coordinate. The TBF
/// stores no coupling: one TBF on one surface needs none.
///
/// # Errors
///
/// The backend's refusal.
///
/// # Panics
///
/// As [`Tbf::new`].
pub fn begin(
    backend: &mut SaCasscf,
    gaussian: fb_aims::gaussian::Gaussian,
    state: usize,
    masses: &[f64],
) -> Result<(Tbf<Converged>, Record), trajectory::Error> {
    let began = Instant::now();
    let tbf = Tbf::new(backend, gaussian, state, masses, Vec::new())?;
    let record = Record::of(&tbf, backend, began);
    Ok((tbf, record))
}

/// One velocity-Verlet step of `dt`, the CASSCF warm from the TBF's carried
/// point, and its record.
///
/// # Errors
///
/// The backend's refusal, or a root flip ([`trajectory::ROOT_FLIP`]); the
/// TBF is left as it was.
pub fn advance(
    backend: &mut SaCasscf,
    tbf: &mut Tbf<Converged>,
    dt: f64,
) -> Result<Record, trajectory::Error> {
    let began = Instant::now();
    tbf.step(backend, dt)?;
    Ok(Record::of(tbf, backend, began))
}

/// One mass per coordinate, from one per atom.
pub fn per_coordinate(masses: &[f64]) -> Vec<f64> {
    masses.iter().flat_map(|&m| [m; 3]).collect()
}
