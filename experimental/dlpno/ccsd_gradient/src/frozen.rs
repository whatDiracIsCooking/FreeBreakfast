//! The frozen-choice DLPNO-CCSD energy, in an orbital stage and a pair stage
//! (#6199): the function the gradient differentiates (`../README.md`, "What
//! is differentiated in CCSD").
//!
//! - [`Frozen::capture`]: everything discrete of one `dlpno_ccsd` run, taken
//!   at the reference geometry.
//! - [`orbital_stage`]: `../mp2_gradient`'s, then `(μ̃ ν̃|K)` and `(i j|K)` from
//!   its LMOs and PAOs over the same maps.
//! - [`pair_stage`]: its result to every pair's PNOs, every LMO's singles
//!   space, the amplitude equations in them at `f_cut = 0`, and the converged
//!   amplitudes.
//! - [`frozen_energy`]: the two in order, `E_CCSD + E_weak + ΔE_PNO`. The
//!   dropped pairs' `ΔE_crude` is `crude`'s to add.
//!
//! The geometry's integrals and the orbitals are `mp2_gradient::frozen`'s
//! [`Integrals`] and [`OrbitalInputs`], and as there every argument of either
//! stage is free: no stage assumes C orthonormal, C diagonalizing `F_ao`, or
//! the pair stage's inputs coming from one set of orbitals.
//! `notes/frozen.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_ccsd::energy::{Amplitudes, Equations, Solution, Solver, Spaces};
use fb_dlpno_ccsd::linalg::matmul;
use fb_dlpno_ccsd::pairs::{Pairs, classify};
use fb_dlpno_ccsd::pno_integrals::{Source, Space, singles_space};
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd::transform_vv::{LikeMaps, PairIntegrals, transform_like};
use fb_dlpno_mp2::energy::{self, Orbitals};
use fb_dlpno_mp2::molecules::TestMolecule;
use fb_dlpno_mp2::pno::{self, Pnos};
use fb_dlpno_mp2_gradient::frozen::{
    self as mp2, FrozenPair, Integrals, OrbitalInputs, PairInputs, PairState,
};
use rayon::prelude::*;

/// Where the gradient's forward pass and every finite difference of it stop:
/// a residual norm of 1e-12.
pub const SOLVER: Solver = Solver {
    residual: 1e-12,
    energy: 1e-12,
    max_iterations: 100,
};

/// Everything discrete of one `dlpno_ccsd` run.
#[derive(Clone, Debug)]
pub struct Frozen {
    /// The fine pass's choices as the MP2 gradient holds them: the SCF, the
    /// maps, the kept pairs, each one's domain, rank and PNO count, the
    /// dipoles' origin and the reference LMOs. The partner lists are empty:
    /// the residual here couples by [`Equations::bases`]' lists.
    pub mp2: mp2::Frozen,
    /// Whether each kept pair is strong, in the order of `mp2.pairs`.
    pub strong: Vec<bool>,
    /// The orbitals of each LMO's singles space.
    pub singles: Vec<usize>,
}

impl Frozen {
    /// The choices `dlpno_ccsd(molecule, thresholds)` makes.
    ///
    /// # Errors
    ///
    /// As `fb_dlpno_ccsd::energy::dlpno_ccsd`'s, but the amplitudes'.
    pub fn capture(molecule: &TestMolecule, thresholds: &CcsdThresholds) -> Result<Frozen> {
        let orbitals = energy::orbitals(molecule)?;
        let pairs = classify(&orbitals, thresholds)?;
        Frozen::of(&orbitals, &pairs, thresholds)
    }

    /// The same from the pairs [`classify`] has made of `orbitals` at
    /// `thresholds`.
    ///
    /// # Errors
    ///
    /// A singles space's eigendecomposition not converging.
    pub fn of(orbitals: &Orbitals, pairs: &Pairs, thresholds: &CcsdThresholds) -> Result<Frozen> {
        let singles_cut = thresholds.singles_pno_scale * thresholds.mp2.t_cut_pno;
        let singles = pairs
            .states
            .iter()
            .filter(|s| s.pair[0] == s.pair[1])
            .map(|s| Ok(singles_space(orbitals, s, singles_cut)?.len()))
            .collect::<Result<_>>()?;
        let choices = pairs.states.iter().map(|state| {
            let of = |&mu: &usize| orbitals.ao_atoms[mu];
            let mut atoms: Vec<usize> = state.domain.paos.iter().map(of).collect();
            atoms.dedup();
            FrozenPair {
                atoms,
                rank: state.domain.len(),
                count: state.pno.pnos.len(),
                kj: Vec::new(),
                ik: Vec::new(),
            }
        });
        Ok(Frozen {
            mp2: mp2::Frozen {
                reference: orbitals.reference.clone(),
                domains: pairs.domains.clone(),
                pairs: choices.collect(),
                ao_atoms: orbitals.ao_atoms.clone(),
                origin: orbitals.lmos.origin,
                lmos: orbitals.lmos.coefficients.clone(),
            },
            strong: pairs.strong.clone(),
            singles,
        })
    }
}

/// What [`orbital_stage`] returns.
#[derive(Clone, Debug)]
pub struct OrbitalStage {
    /// The localization, and what the MP2 pair stage reads: the slabs, the
    /// PAOs with `S̃` and `F̃`, `F_ij` and the metric.
    pub mp2: mp2::OrbitalStage,
    /// `(μ̃ ν̃|K)` and `(i j|K)`.
    pub like: PairIntegrals,
}

/// The orbital stage: `mp2_gradient::frozen::orbital_stage`, then
/// [`transform_like`] of its LMOs and PAOs over the frozen maps.
///
/// # Errors
///
/// As `mp2_gradient::frozen::orbital_stage`.
pub fn orbital_stage(
    frozen: &Frozen,
    integrals: &Integrals,
    orbitals: &OrbitalInputs<'_>,
) -> Result<OrbitalStage> {
    let mp2 = mp2::orbital_stage(&frozen.mp2, integrals, orbitals)?;
    let like = transform_like(
        &integrals.eri,
        &integrals.basis,
        &integrals.aux,
        &mp2.localized.coefficients,
        &mp2.inputs.paos.coefficients,
        &LikeMaps::from(&frozen.mp2.domains),
    );
    Ok(OrbitalStage { mp2, like })
}

/// What [`pair_stage`] returns.
#[derive(Clone, Debug)]
pub struct PairStage {
    /// Each kept pair's domain, exchange block and PNOs, in the order of
    /// `Frozen::mp2.pairs`.
    pub pairs: Vec<PairState>,
    /// Per LMO, its singles space in the diagonal pair's PAOs: the same
    /// density's eigenvectors, kept to `Frozen::singles`.
    pub singles: Vec<Pnos>,
    /// The amplitude equations: the spaces over their redundant PAOs, the
    /// overlaps, every pair's blocks.
    pub equations: Equations,
    /// The converged amplitudes, a weak pair's its semicanonical ones.
    pub solution: Solution,
    /// `E_CCSD`, the strong pairs' energies, hartree.
    pub e_strong: f64,
    /// `E_weak`, the weak pairs' semicanonical energies in their whole PAO
    /// domains, hartree.
    pub e_weak: f64,
    /// `ΔE_PNO` of the strong pairs, hartree.
    pub delta_e_pno: f64,
}

impl PairStage {
    /// The frozen energy `E_CCSD + E_weak + ΔE_PNO`, hartree.
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.e_strong + self.e_weak + self.delta_e_pno
    }
}

/// The pair stage: per pair the domain at its rank, the local fit and the
/// PNOs at their count; per LMO its singles space at its count; then the
/// amplitude equations at `f_cut = 0`, solved from the semicanonical
/// doubles and no singles until `solver`'s tolerances are met.
///
/// No threshold is read, so the result is a smooth function of `inputs` and
/// `like` as long as no pair density's occupations, and no domain's overlap
/// eigenvalues, meet across a frozen cut.
///
/// # Errors
///
/// An eigendecomposition or the amplitudes not converging, or a local
/// metric block that is not positive definite.
#[debug_requires(eq!(frozen.strong.len(), frozen.mp2.pairs.len()), "each pair has its class")]
#[debug_requires(eq!(frozen.singles.len(), frozen.mp2.n_lmo()), "each LMO has its singles count")]
#[debug_requires(eq!(inputs.fock.len(), frozen.mp2.n_lmo().pow(2)), "fock is n × n")]
pub fn pair_stage(
    frozen: &Frozen,
    inputs: &PairInputs,
    like: &PairIntegrals,
    solver: &Solver,
) -> Result<PairStage> {
    let domains = &frozen.mp2.domains;
    // Its residual has no partner and is asked for nothing: the call is the
    // pairs' states alone.
    let pairs = mp2::pair_stage(&frozen.mp2, inputs, f64::INFINITY)?.pairs;
    let fock = |i: usize| inputs.fock[i * (frozen.mp2.n_lmo() + 1)];

    let diagonal = domains
        .pairs
        .iter()
        .zip(&pairs)
        .filter(|([i, j], _)| i == j);
    let single = |(([i, _], state), &count): ((&[usize; 2], &PairState), &usize)| {
        let (domain, f) = (&state.domain, fock(*i));
        let pnos = pno::pair_at_count(&state.exchange, &domain.energies, f, f, true, count)?.pnos;
        let (d, m) = (domain.paos.len(), domain.len());
        let q = matmul(
            &domain.transform,
            (d, m),
            false,
            &pnos.transform,
            (m, count),
            false,
        );
        let space = Space::new(&inputs.paos, domain.paos.clone(), q);
        Ok((pnos, space))
    };
    let (singles, single): (Vec<Pnos>, Vec<Space>) = diagonal
        .zip(&frozen.singles)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(single)
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .unzip();

    let equations = Equations::from_spaces(
        &Source {
            metric: &inputs.metric,
            slabs: &inputs.slabs,
            like,
        },
        &inputs.paos,
        &inputs.fock,
        Spaces {
            pairs: domains.pairs.clone(),
            strong: frozen.strong.clone(),
            aux: &domains.pair_aux,
            pair: pairs
                .par_iter()
                .map(|s| Space::new(&inputs.paos, s.domain.paos.clone(), s.q.clone()))
                .collect(),
            single,
        },
        0.0,
    )?;
    let start = Amplitudes {
        t1: singles.iter().map(|s| vec![0.0; s.len()]).collect(),
        t2: domains
            .pairs
            .iter()
            .zip(&pairs)
            .map(|(&[i, j], s)| {
                pno::amplitudes(&s.pno.exchange, &s.pno.pnos.energies, fock(i), fock(j))
            })
            .collect(),
    };
    let solution = equations.solve(start, solver)?;
    let sum = |strong: bool, of: fn(&PairState) -> f64| -> f64 {
        let kept = pairs.iter().zip(&frozen.strong);
        kept.filter(|&(_, &s)| s == strong)
            .map(|(p, _)| of(p))
            .sum()
    };
    Ok(PairStage {
        e_strong: equations.energy(&solution.amplitudes),
        e_weak: sum(false, |p| p.pno.energy_pao),
        delta_e_pno: sum(true, |p| p.pno.correction),
        pairs,
        singles,
        equations,
        solution,
    })
}

/// The frozen energy `E_CCSD + E_weak + ΔE_PNO`, hartree, at `integrals`'
/// geometry and `orbitals`: [`pair_stage`] of [`orbital_stage`].
///
/// # Errors
///
/// As the two stages.
pub fn frozen_energy(
    frozen: &Frozen,
    integrals: &Integrals,
    orbitals: &OrbitalInputs<'_>,
    solver: &Solver,
) -> Result<f64> {
    let stage = orbital_stage(frozen, integrals, orbitals)?;
    Ok(pair_stage(frozen, &stage.mp2.inputs, &stage.like, solver)?.energy())
}
