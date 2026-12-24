//! The nuclear gradient of the DLPNO-MP2 correlation energy at frozen maps
//! (#5765): the reverse pass's adjoints, the orbitals' response to the
//! geometry, and the contraction with the integrals' derivatives.
//!
//! - [`gradient`]: the whole, from a molecule and its thresholds;
//!   [`frozen_gradient`] at choices already captured.
//! - [`relax`]: from the adjoints of `(C_core, C_val, F_ao)` of any energy
//!   that a rotation inside the core or inside the valence leaves alone,
//!   the matrices the Fock and the overlap derivatives are contracted
//!   with.
//!
//! `../README.md`, "The SCF", is the method, `notes/gradient.md` the
//! account.

use std::time::Instant;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::molecules::{Golden, TestMolecule};
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_host_scf::cphf;
use fb_host_scf::jk::{Fit, jk};
use fb_host_scf::rhf::Scf;
use fb_integrals_host::s_overlap_gradient::overlap_gradient;

use crate::explicit::{ExplicitGradient, explicit_gradient};
use crate::fock_gradient::fock_gradient;
use crate::frozen::{Frozen, Integrals, OrbitalInputs, ao_fock, orbital_stage, pair_stage};
use crate::orbitals::orbitals_adjoint;
use crate::pairs::{PairDiagnostics, PnoResponse, pairs_adjoint};

/// The residual's tolerance, hartree. The adjoints are in error to first
/// order in it, and three more updates than 1e-11 leave rounding alone.
pub const RESIDUAL_TOLERANCE: f64 = 1e-13;

/// The z-vector equation's tolerance: the largest element of its residual,
/// hartree.
pub const Z_TOLERANCE: f64 = 1e-10;

/// The gradient of the frozen correlation energy and what it is made of.
/// Every gradient is `3 N` numbers in hartree per bohr, atom A's axis k at
/// `3 A + k`; the SCF energy's own is not in it.
#[derive(Clone, Debug)]
pub struct Gradient {
    /// `E_iterated + ΔE_PNO`, hartree.
    pub energy: f64,
    /// `dE/dx`, the sum of [`Gradient::terms`].
    pub total: Vec<f64>,
    /// The integrals' derivatives at fixed orbitals and AO Fock matrix.
    pub explicit: ExplicitGradient,
    /// `⟨F̄_ao, F^(x)⟩`: the Fock matrix's derivative at a fixed density.
    pub fock: Vec<f64>,
    /// The same contraction with the core-valence and the z-vector
    /// densities, [`Relaxed::fock_response`].
    pub response: Vec<f64>,
    /// The energy-weighted density with the overlap's derivative.
    pub energy_weighted: Vec<f64>,
    /// The z-vector equation's Fock builds.
    pub iterations: usize,
    /// One per pair, in the order of `Frozen::domains.pairs`.
    pub diagnostics: Vec<PairDiagnostics>,
    /// The wall time of each stage, seconds, in the order they ran; the
    /// first three are the frozen energy's.
    pub seconds: Vec<(&'static str, f64)>,
}

impl Gradient {
    /// Every term, by name.
    #[must_use]
    pub fn terms(&self) -> Vec<(&'static str, &[f64])> {
        let mut terms = self.explicit.terms().to_vec();
        terms.push(("Fock", &self.fock));
        terms.push(("orbital response", &self.response));
        terms.push(("energy-weighted", &self.energy_weighted));
        terms
    }
}

/// The nuclear gradient of `molecule`'s DLPNO-MP2 correlation energy at
/// `thresholds`, every choice they make frozen at this geometry: the
/// derivative of `E_iterated + ΔE_PNO`, the orbitals relaxed. `ΔE_DIP` and
/// the SCF energy are left out. The orbitals are the energy's own, the
/// DF-RHF [`Frozen::capture`] converged.
///
/// # Errors
///
/// As [`Frozen::capture`] and [`frozen_gradient`].
pub fn gradient(molecule: &TestMolecule, thresholds: &Thresholds) -> Result<Gradient> {
    let frozen = Frozen::capture(molecule, thresholds)?;
    frozen_gradient(molecule, &frozen, &frozen.reference, PnoResponse::Relaxed)
}

/// [`gradient`] at choices captured at `molecule`'s geometry, from the
/// orbitals of `reference`, any converged DF-RHF there: the error is linear
/// in how far it is from self-consistency. With
/// [`PnoResponse::Unrelaxed`] it is no energy's derivative.
///
/// # Errors
///
/// As the stages, their adjoints and [`relax`].
pub fn frozen_gradient(
    molecule: &TestMolecule,
    frozen: &Frozen,
    reference: &Golden,
    response: PnoResponse,
) -> Result<Gradient> {
    let mut clock = Clock::start();
    let integrals = Integrals::new(molecule.basis()?, molecule.aux_basis()?, frozen.origin);
    let f_ao = ao_fock(reference);
    let orbitals = OrbitalInputs {
        c_core: &reference.c[..reference.nao * reference.n_frozen],
        c_val: reference.valence(),
        f_ao: &f_ao,
    };
    clock.lap("integrals");
    let stage = orbital_stage(frozen, &integrals, &orbitals)?;
    clock.lap("orbital stage");
    let pairs = pair_stage(frozen, &stage.inputs, RESIDUAL_TOLERANCE)?;
    clock.lap("pair stage");
    let reverse = pairs_adjoint(frozen, &stage.inputs, &pairs, response)?;
    clock.lap("pair stage backwards");
    let adjoint = orbitals_adjoint(
        frozen,
        &integrals,
        &orbitals,
        &stage,
        reverse.fit,
        reverse.paos,
        &reverse.fock,
    )?;
    clock.lap("orbital stage backwards");
    let explicit = explicit_gradient(&integrals, frozen.origin, &adjoint);
    clock.lap("integral derivatives");

    let scf = scf(molecule, reference)?;
    let c_bar = [adjoint.c_core, adjoint.c_val].concat();
    let relaxed = relax(
        &scf,
        &integrals.overlap,
        reference.n_frozen,
        &c_bar,
        &adjoint.f_ao,
    )?;
    clock.lap("orbital response");
    let mut out = Gradient {
        energy: pairs.energy(),
        total: Vec::new(),
        explicit,
        fock: fock_gradient(molecule, &scf.density, &adjoint.f_ao)?,
        response: fock_gradient(molecule, &scf.density, &relaxed.fock_response)?,
        energy_weighted: overlap_gradient(&integrals.basis, &relaxed.overlap),
        iterations: relaxed.iterations,
        diagnostics: reverse.diagnostics,
        seconds: Vec::new(),
    };
    clock.lap("Fock derivatives");
    out.seconds = clock.laps;
    let terms = out.terms();
    let total = (0..out.fock.len())
        .map(|x| terms.iter().map(|(_, term)| term[x]).sum())
        .collect();
    out.total = total;
    Ok(out)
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

/// An energy's relaxed matrices in the AOs, both `nao × nao`: its total
/// derivative is `⟨F̄, F^(x)⟩ + ⟨W̄, S^x⟩` beside what it depends on
/// explicitly, `F^(x)` the Fock matrix's derivative at a fixed density.
#[derive(Clone, Debug)]
pub struct Relaxed {
    /// What the orbital response adds to `F̄_ao`: minus the core-valence
    /// and the occupied-virtual multipliers' densities, symmetric.
    pub fock_response: Vec<f64>,
    /// The energy-weighted density `C W̄ Cᵀ`, not symmetric.
    pub overlap: Vec<f64>,
    /// The z-vector equation's Fock builds.
    pub iterations: usize,
}

/// An SCF, read or computed, as `host_scf`'s response takes it: its orbitals and
/// energies, the density and the Fock matrix they give, and the fit over
/// `molecule`'s sets.
///
/// # Errors
///
/// A set is not carried, or the fitting metric is not positive definite.
pub fn scf(molecule: &TestMolecule, reference: &Golden) -> Result<Scf> {
    let shape = (reference.nao, reference.n_occupied);
    let mut density = matmul(
        reference.occupied(),
        shape,
        false,
        reference.occupied(),
        shape,
        true,
    );
    density.iter_mut().for_each(|x| *x *= 2.0);
    Ok(Scf {
        energy: reference.e_rhf,
        c: reference.c.clone(),
        orbital_energies: reference.mo_energy.clone(),
        density,
        fock: ao_fock(reference),
        occupied: reference.n_occupied,
        iterations: 0,
        // Hartree-Fock: the whole exchange, which `cphf` reads here.
        exchange: 1.0,
        fit: Fit::new(&molecule.basis()?, &molecule.aux_basis()?)?,
        long_range: None,
    })
}

/// The orbital response of an energy `E(C_core, C_val, F_ao)` at the
/// converged `scf`, whose first `n_core` orbitals are the core: `c_bar` is
/// `[C̄_core, C̄_val]`, `nao × occupied`, `f_bar` `F̄_ao`, symmetric, and
/// `overlap` S. The orbitals follow the geometry by `Cᵀ S C = 1`,
/// `F_ai = 0` and `F_ci = 0`, c core and i valence.
///
/// # Errors
///
/// As `fb_host_scf::cphf::solve`: the z-vector equation is not solved to
/// [`Z_TOLERANCE`], or the SCF is not a minimum.
#[debug_requires(eq!(c_bar.len(), scf.c.len() / scf.nmo() * scf.occupied), "c_bar is nao × occupied")]
#[debug_requires(eq!(f_bar.len(), scf.density.len()), "f_bar is nao × nao")]
#[debug_requires(eq!(overlap.len(), scf.density.len()), "overlap is nao × nao")]
#[debug_requires(n_core <= scf.occupied, "the core is occupied")]
pub fn relax(
    scf: &Scf,
    overlap: &[f64],
    n_core: usize,
    c_bar: &[f64],
    f_bar: &[f64],
) -> Result<Relaxed> {
    let (nmo, nocc) = (scf.nmo(), scf.occupied);
    let nao = scf.c.len() / nmo;
    let (square, all, occ) = ((nao, nao), (nao, nmo), (nao, nocc));
    let (c_occ, c_vir) = scf.c.split_at(nao * nocc);
    let eps = &scf.orbital_energies;
    // A = Cᵀ C̄ and Y = A + 4 Cᵀ G[F̄] C_occ, nmo × nocc.
    let a = matmul(&scf.c, all, true, c_bar, occ, false);
    let lagrangian = |f_bar: &[f64]| -> Vec<f64> {
        let (j, k) = jk(&scf.fit, f_bar);
        let g: Vec<f64> = j.iter().zip(&k).map(|(j, k)| 4.0 * (j - 0.5 * k)).collect();
        let gc = matmul(&g, square, false, c_occ, occ, false);
        let mut y = matmul(&scf.c, all, true, &gc, occ, false);
        y.iter_mut().zip(&a).for_each(|(y, a)| *y += a);
        y
    };

    // Core-valence: z_ci = (A_ci − A_ic) / (ε_c − ε_i), c in the core.
    let mut z_core = vec![0.0; nocc * nocc];
    for i in n_core..nocc {
        for c in 0..n_core {
            z_core[c + nocc * i] = (a[c + nmo * i] - a[i + nmo * c]) / (eps[c] - eps[i]);
        }
    }
    let half = matmul(c_occ, occ, false, &z_core, (nocc, nocc), false);
    let mut fock_response = symmetrized(&matmul(&half, occ, false, c_occ, occ, true), nao, -0.5);

    // Occupied-virtual: H z = Y_ai, passed as −C_virᵀ h¹ C_occ.
    let y = lagrangian(&sum(f_bar, &fock_response));
    let nvir = nmo - nocc;
    let y_vir: Vec<f64> = (0..nocc)
        .flat_map(|i| &y[nocc + nmo * i..nmo * (i + 1)])
        .copied()
        .collect();
    let half = matmul(c_vir, (nao, nvir), false, &y_vir, (nvir, nocc), false);
    let density = symmetrized(&matmul(&half, occ, false, c_occ, occ, true), nao, -1.0);
    let half = matmul(overlap, square, false, &density, square, false);
    let perturbation = matmul(&half, square, false, overlap, square, false);
    let response = cphf::solve(
        scf,
        &[&perturbation],
        None,
        &cphf::Options {
            tolerance: Z_TOLERANCE,
            ..cphf::Options::default()
        },
    )?;
    let z = &response.solutions[0];
    for (f, d) in fock_response.iter_mut().zip(&response.densities[0]) {
        *f -= 0.25 * d;
    }

    // W̄ at the final F̄, over the ordered pairs (p, i), i occupied; the
    // valence-core block is carried by the core-valence one.
    let y = lagrangian(&sum(f_bar, &fock_response));
    let mut w = vec![0.0; nmo * nocc];
    for i in 0..nocc {
        for p in 0..nmo {
            w[p + nmo * i] = if p >= nocc {
                eps[i] * z[p - nocc + nvir * i]
            } else if (p < n_core) == (i < n_core) {
                -0.5 * y[p + nmo * i]
            } else if p < n_core {
                eps[i] * z_core[p + nocc * i] - y[i + nmo * p]
            } else {
                0.0
            };
        }
    }
    let cw = matmul(&scf.c, all, false, &w, (nmo, nocc), false);
    Ok(Relaxed {
        fock_response,
        overlap: matmul(&cw, occ, false, c_occ, occ, true),
        iterations: response.iterations[0],
    })
}

fn sum(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

/// `factor (A + Aᵀ)` of the `n × n` A.
fn symmetrized(a: &[f64], n: usize, factor: f64) -> Vec<f64> {
    (0..n * n)
        .map(|k| factor * (a[k] + a[k / n + (k % n) * n]))
        .collect()
}
