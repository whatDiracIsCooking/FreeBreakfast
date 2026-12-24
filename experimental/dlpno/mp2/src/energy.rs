//! The DLPNO-MP2 pipeline end to end (#5534; `../README.md`, "The
//! pipeline"), cut into stages that each return their state (#5732):
//! [`dlpno_mp2`] is their composition and adds nothing of its own but the
//! order and the wall times. A higher method (`../ccsd`) calls the stages
//! itself, with its own thresholds and more than once.
//!
//! 1. [`orbitals()`]: C and ε from the molecule's own DF-RHF
//!    ([`TestMolecule::computed`]); [`localize()`] the valence orbitals (the
//!    LMOs, their centroids and `F_ij`). [`Orbitals::from_reference`] takes
//!    any reference's orbitals and AO Fock matrix instead (#6311);
//! 2. and, in the same stage, [`Paos::new`], the redundant PAOs; [`doi()`]
//!    `DOI(i, μ̃)` and `DOI(i, j)` on [`doi::grid`]; the Coulomb metric;
//! 3. [`pairs`]: [`prescreen`]'s pair list and `ΔE_DIP`;
//! 4. [`domains()`]: every map ([`Domains::new`]), at a pair list;
//! 5. [`half_transform`]: the `(i μ̃|K)` slabs ([`transform()`]);
//! 6. [`pair_states`], per pair, on rayon: the pair domain's
//!    quasi-canonical PAOs ([`Paos::domain`]), `K^ij` ([`exchange_block`])
//!    carried to them, the PNOs, their energies and `ΔE_PNO(ij)`
//!    ([`pno::pair`]);
//! 7. [`equations`]: the PNO–PNO overlaps `S^{ij,kl} = Q^ijᵀ S̃ Q^kl` of the
//!    coupled pairs, `Q^ij` the pair's PNOs in its redundant PAOs;
//! 8. [`residual::solve`];
//! 9. [`assemble`]: `E = E_iterated + ΔE_PNO + ΔE_DIP`
//!    ([`Energy::correlation`]).
//!
//! `notes/energy.md` is the account.

use std::time::{Duration, Instant};

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use rayon::prelude::*;

use crate::doi::{self, doi};
use crate::domains::{Domains, Inputs};
use crate::eri3::Eri3;
use crate::linalg::matmul;
use crate::local_fit::{self, exchange_block};
use crate::localize::{
    self, Localized, charge_center, dipole_integrals, localize, localize_from_fock,
};
use crate::molecules::{Golden, TestMolecule};
use crate::pao::{self, Domain, Paos};
use crate::pno;
use crate::prescreen::{self, Lmos, PairList};
use crate::residual::{self, Equations, Partner, Solution, Solver};
use crate::sparse_map::SparseMap;
use crate::thresholds::Thresholds;
use crate::transform::{TransformMaps, Transformed, transform};

/// Wall time of each stage of [`dlpno_mp2`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Timings {
    /// The DF-RHF the pipeline starts from: no part of [`Timings::total`].
    pub scf: Duration,
    /// Reading the bases, Foster–Boys.
    pub localize: Duration,
    /// The redundant PAOs.
    pub pao: Duration,
    /// The grid and both DOI matrices.
    pub doi: Duration,
    /// The prescreening orbitals and the pair list.
    pub prescreen: Duration,
    /// Every sparse map.
    pub domains: Duration,
    /// The Coulomb metric and the sparse three-index transformation.
    pub transform: Duration,
    /// Per pair: domain, local fit, PNOs.
    pub pairs: Duration,
    /// The PNO–PNO overlaps of the coupled pairs.
    pub overlaps: Duration,
    /// The residual iterations.
    pub residual: Duration,
}

impl Timings {
    /// Every stage of the DLPNO-MP2 summed: the SCF it starts from is apart.
    #[must_use]
    pub fn total(&self) -> Duration {
        self.localize
            + self.pao
            + self.doi
            + self.prescreen
            + self.domains
            + self.transform
            + self.pairs
            + self.overlaps
            + self.residual
    }
}

/// One kept pair's share of the energy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairEnergy {
    /// The pair `[i, j]`, `i ≤ j`, valence LMO indices.
    pub pair: [usize; 2],
    /// Its Eq. 14 term at the converged amplitudes, hartree.
    pub energy: f64,
    /// `ΔE_PNO(ij)`, hartree.
    pub correction: f64,
    /// Its PNOs.
    pub pnos: usize,
}

/// The DLPNO-MP2 correlation energy and what the close-out tabulates.
#[derive(Clone, Debug)]
pub struct Energy {
    /// `E_iterated`: Eq. 14 at the converged PNO amplitudes, hartree.
    pub iterated: f64,
    /// `ΔE_PNO = Σ_ij ΔE_PNO(ij)`, hartree.
    pub delta_e_pno: f64,
    /// `ΔE_DIP`, the dropped pairs' dipole estimate, hartree.
    pub delta_e_dip: f64,
    /// Every kept pair, in `Domains::pairs`' order.
    pub pairs: Vec<PairEnergy>,
    /// Pairs `i < j` the prescreening dropped.
    pub pairs_dropped: usize,
    /// The mean pair PAO domain, in atoms.
    pub mean_pao_atoms: f64,
    /// The mean pair fitting domain, in atoms.
    pub mean_aux_atoms: f64,
    /// The mean PNOs per pair.
    pub mean_pnos: f64,
    /// Three-index integrals `(μν|K)` the transformation computed.
    pub integrals: usize,
    /// The dense count, `nao² naux`.
    pub dense_integrals: usize,
    /// The residual solver's Jacobi updates.
    pub iterations: usize,
    /// Each stage's wall time.
    pub timings: Timings,
}

impl Energy {
    /// `E = E_iterated + ΔE_PNO + ΔE_DIP`, hartree.
    #[must_use]
    pub fn correlation(&self) -> f64 {
        self.iterated + self.delta_e_pno + self.delta_e_dip
    }

    /// The pairs kept, diagonal ones included.
    #[must_use]
    pub fn pairs_kept(&self) -> usize {
        self.pairs.len()
    }
}

/// Steps 1 and 2, which no threshold enters: the reference, the localized
/// orbitals, the PAOs, the differential overlaps and the Coulomb metric.
/// Column-major arrays; occupied indices run over the valence LMOs.
#[derive(Clone, Debug)]
pub struct Orbitals {
    /// The reference: [`orbitals()`]' DF-RHF, or [`Orbitals::from_reference`]'s
    /// argument. Every later stage reads its `nao` and `s` alone: its
    /// closed-shell counts, C and ε do not describe a reference with active
    /// orbitals, whose LMOs [`Orbitals::n_lmo`] counts.
    pub reference: Golden,
    /// The orbital basis, placed.
    pub basis: BasisSet,
    /// The fitting set, placed.
    pub aux: BasisSet,
    /// The AO dipole integrals the LMOs were localized in.
    pub dipoles: Vec<f64>,
    /// The LMOs, their centroids and `F_ij`.
    pub lmos: Localized,
    /// `F_ii`, the diagonal of `lmos.fock`, hartree.
    pub fock_diagonal: Vec<f64>,
    /// The redundant PAOs, `S̃` and `F̃`.
    pub paos: Paos,
    /// `DOI(i, μ̃)`, `nao × n`, PAO index fastest.
    pub doi_pao: Vec<f64>,
    /// `DOI(i, j)`, `n × n`.
    pub doi_lmo: Vec<f64>,
    /// The Coulomb metric `(K|L)`, packed lower triangle.
    pub metric: Vec<f64>,
    /// The atom of each AO, and so of each PAO.
    pub ao_atoms: Vec<usize>,
    /// The atom of each aux function.
    pub aux_atoms: Vec<usize>,
    /// Wall times of `scf`, `localize`, `pao`, `doi` and, under `transform`, the
    /// metric; the other stages zero.
    pub timings: Timings,
}

impl Orbitals {
    /// Steps 1 and 2 from any reference's orbitals: `c_local` (`nao × n`)
    /// are localized, by [`localize_from_fock`]; the PAOs are projected
    /// against `c_internal` ([`Paos::from_fock`]), which is every orbital
    /// that is not virtual, in any order: the frozen core, `c_local` and
    /// anything else occupied, a CASSCF's active orbitals among them, which
    /// are not localized. `f_ao` is the symmetric AO Fock matrix, hartree,
    /// that `F_ij` and `F̃` are made from; no orbital need diagonalize it.
    /// Of `reference` only `nao` and `s` are read, here and by every later
    /// stage. [`Timings::scf`] is zero.
    ///
    /// # Errors
    ///
    /// As [`orbitals()`]', but the SCF's.
    #[debug_requires(eq!(reference.s.len(), reference.nao * reference.nao), "s is nao × nao")]
    #[debug_requires(eq!(f_ao.len(), reference.nao * reference.nao), "f_ao is nao × nao")]
    #[debug_requires(eq!(c_local.len() % reference.nao, 0), "c_local is nao × n")]
    #[debug_requires(eq!(c_internal.len() % reference.nao, 0), "c_internal is nao × n_internal")]
    #[debug_requires(spans(&reference, c_internal, c_internal), "c_internal is orthonormal in s")]
    #[debug_requires(
        spans(&reference, c_internal, c_local),
        "c_local is orthonormal in s and within c_internal's span"
    )]
    pub fn from_reference(
        molecule: &TestMolecule,
        reference: Golden,
        c_local: &[f64],
        c_internal: &[f64],
        f_ao: &[f64],
    ) -> Result<Orbitals> {
        Orbitals::build(
            molecule,
            reference,
            Duration::ZERO,
            |reference, dipoles, origin| {
                let options = localize::Options::default();
                localize_from_fock(dipoles, reference.nao, c_local, f_ao, origin, &options)
            },
            |reference, atoms| Paos::from_fock(&reference.s, c_internal, f_ao, atoms),
        )
    }

    /// Steps 1 and 2 past the reference, which took `scf`: the LMOs of
    /// `localized(reference, dipoles, origin)`, the PAOs of
    /// `projected(reference, ao_atoms)`, and what is made of the two.
    fn build(
        molecule: &TestMolecule,
        reference: Golden,
        scf: Duration,
        localized: impl FnOnce(&Golden, &[f64], [f64; 3]) -> Result<Localized>,
        projected: impl FnOnce(&Golden, Vec<usize>) -> Result<Paos>,
    ) -> Result<Orbitals> {
        let mut timings = Timings {
            scf,
            ..Timings::default()
        };
        let mut clock = Clock::start();

        // 1. The LMOs.
        let basis = molecule.basis()?;
        let aux = molecule.aux_basis()?;
        let origin = charge_center(&molecule.molecule);
        let dipoles = dipole_integrals(&basis, origin);
        let lmos = localized(&reference, &dipoles, origin)?;
        let n = lmos.n;
        let fock_diagonal: Vec<f64> = (0..n).map(|i| lmos.fock[i + i * n]).collect();
        timings.localize = clock.lap();

        // 2. The PAOs and the differential overlaps.
        let ao_atoms = pao::ao_atoms(&basis);
        let aux_atoms = pao::ao_atoms(&aux);
        let paos = projected(&reference, ao_atoms.clone())?;
        timings.pao = clock.lap();
        let grid = doi::grid(&molecule.molecule)?;
        let overlaps = |x: &[f64]| doi(&basis, &grid.points, &grid.weights, x, &lmos.coefficients);
        let doi_pao = overlaps(&paos.coefficients);
        let doi_lmo = overlaps(&lmos.coefficients);
        timings.doi = clock.lap();
        let metric = fb_integrals_host::df_metric::metric(&aux);
        timings.transform = clock.lap();
        Ok(Orbitals {
            reference,
            basis,
            aux,
            dipoles,
            lmos,
            fock_diagonal,
            paos,
            doi_pao,
            doi_lmo,
            metric,
            ao_atoms,
            aux_atoms,
            timings,
        })
    }

    /// The LMOs.
    #[must_use]
    pub fn n_lmo(&self) -> usize {
        self.lmos.n
    }

    /// AOs, and so redundant PAOs.
    #[must_use]
    pub fn nao(&self) -> usize {
        self.reference.nao
    }

    /// Atoms.
    #[must_use]
    pub fn n_atoms(&self) -> usize {
        self.basis.natoms() as usize
    }
}

/// A stopwatch: each [`Clock::lap`] is the time since the last.
struct Clock(Instant);

impl Clock {
    fn start() -> Clock {
        Clock(Instant::now())
    }

    fn lap(&mut self) -> Duration {
        let now = Instant::now();
        let lap = now - self.0;
        self.0 = now;
        lap
    }
}

/// `c` is orthonormal in `reference.s` and in the span of the orthonormal
/// `internal`, each to 1e-8: `Mᵀ M = 1`, `M = internalᵀ S c`. Asked of
/// `internal` itself, `M` is its Gram matrix, so it is orthonormal.
fn spans(reference: &Golden, internal: &[f64], c: &[f64]) -> bool {
    let nao = reference.nao;
    let (m, n) = (internal.len() / nao, c.len() / nao);
    let sc = matmul(&reference.s, (nao, nao), false, c, (nao, n), false);
    let overlap = matmul(internal, (nao, m), true, &sc, (nao, n), false);
    matmul(&overlap, (m, n), true, &overlap, (m, n), false)
        .iter()
        .enumerate()
        .all(|(at, x)| (x - f64::from(at % (n + 1) == 0)).abs() <= 1e-8)
}

/// Steps 1 and 2: `molecule`'s DF-RHF reference, its Foster–Boys LMOs, the
/// PAOs, both differential overlap matrices and the Coulomb metric. `F_ij`
/// and `F̃` are made from the canonical orbitals and energies, not from an
/// AO Fock matrix as [`Orbitals::from_reference`]'s, which differs in the
/// last bits (`notes/energy.md`, "Any reference").
///
/// # Errors
///
/// A basis that cannot be read, the SCF or Foster–Boys not converging, a PAO
/// with no norm, a grid that cannot be built.
pub fn orbitals(molecule: &TestMolecule) -> Result<Orbitals> {
    let mut clock = Clock::start();
    let reference = molecule.computed()?;
    Orbitals::build(
        molecule,
        reference,
        clock.lap(),
        |reference, dipoles, origin| {
            localize(
                dipoles,
                reference.nao,
                reference.valence(),
                reference.valence_energies(),
                origin,
                &localize::Options::default(),
            )
        },
        |reference, atoms| {
            Paos::new(
                &reference.s,
                &reference.c,
                &reference.mo_energy,
                reference.n_occupied,
                atoms,
            )
        },
    )
}

/// Step 3: the pair list `L(i→j)` at `thresholds` and `ΔE_DIP`, the dropped
/// pairs' dipole estimate.
///
/// # Errors
///
/// A prescreening domain's eigendecomposition not converging.
pub fn pairs(orbitals: &Orbitals, thresholds: &Thresholds) -> Result<PairList> {
    let estimates = prescreen::orbitals(
        &Lmos {
            coefficients: &orbitals.lmos.coefficients,
            centroids: &orbitals.lmos.centroids,
            fock: &orbitals.fock_diagonal,
        },
        &orbitals.dipoles,
        &orbitals.paos,
        &orbitals.doi_pao,
        orbitals.n_atoms(),
        thresholds,
    )?;
    Ok(prescreen::pair_list(
        &estimates,
        &orbitals.doi_lmo,
        thresholds,
    ))
}

/// Step 4: every sparse map at `pair_list` (symmetric, every diagonal pair
/// in: [`pairs`]' or a sublist of it) and `thresholds`.
#[must_use]
pub fn domains(orbitals: &Orbitals, pair_list: &SparseMap, thresholds: &Thresholds) -> Domains {
    Domains::new(
        &Inputs {
            nao: orbitals.nao(),
            n_occ: orbitals.n_lmo(),
            n_atoms: orbitals.n_atoms(),
            lmo: &orbitals.lmos.coefficients,
            pao: &orbitals.paos.coefficients,
            overlap: &orbitals.reference.s,
            doi: &orbitals.doi_pao,
            pair_list,
            ao_atoms: &orbitals.ao_atoms,
            aux_atoms: &orbitals.aux_atoms,
        },
        thresholds,
    )
}

/// Step 5: the `(i μ̃|K)` slabs over `domains`' maps.
#[must_use]
pub fn half_transform(orbitals: &Orbitals, domains: &Domains) -> Transformed {
    transform(
        &Eri3::new(&orbitals.basis, &orbitals.aux),
        &orbitals.basis,
        &orbitals.aux,
        &orbitals.lmos.coefficients,
        &orbitals.paos.coefficients,
        &TransformMaps {
            aux_to_ao_lmo: &domains.aux_lmo_ao,
            aux_to_ao_pao: &domains.aux_pao_ao,
            aux_to_lmo: &domains.aux_lmo,
            lmo_to_ao: &domains.lmo_ao,
            pao_to_ao: &domains.pao_ao,
            lmo_to_pao_ext: &domains.ext_pao,
        },
    )
}

/// One pair after step 6: its domain, its exchange block there, and its
/// PNOs. "The PAOs" of `exchange` and `pno` are the domain's
/// quasi-canonical non-redundant ones, `m = domain.len()` of them.
#[derive(Clone, Debug)]
pub struct PairState {
    /// The pair `[i, j]`, `i ≤ j`.
    pub pair: [usize; 2],
    /// The pair domain: its redundant PAOs (the pair map's row), the
    /// quasi-canonical PAOs in them and their energies.
    pub domain: Domain,
    /// `K^ij`, the locally fitted exchange block in the PAOs, `m × m`.
    pub exchange: Vec<f64>,
    /// The PNOs in the PAOs, the exchange block in the PNOs, the
    /// semicanonical pair energy in the full PAO space and `ΔE_PNO(ij)`.
    pub pno: pno::Pair,
    /// `Q = T d`, `domain.paos.len() × pno.pnos.len()`: the PNOs in the
    /// redundant PAOs.
    pub q: Vec<f64>,
    /// The pair PAO domain's atoms, counted.
    pub pao_atoms: usize,
    /// The pair fitting domain's atoms, counted.
    pub aux_atoms: usize,
}

/// Step 6, one rayon task per pair of `domains.pairs` and in its order: the
/// pair domain's quasi-canonical PAOs, the local fit's exchange block
/// carried to them, the semicanonical pair energy, the PNOs at
/// `thresholds.t_cut_pno` and `ΔE_PNO`.
///
/// # Errors
///
/// An eigendecomposition not converging, or a local metric block that is
/// not positive definite.
pub fn pair_states(
    orbitals: &Orbitals,
    domains: &Domains,
    transformed: &Transformed,
    thresholds: &Thresholds,
) -> Result<Vec<PairState>> {
    let slabs: Vec<local_fit::Slab<'_>> = transformed
        .slabs
        .iter()
        .map(|s| local_fit::Slab {
            values: &s.values,
            paos: &s.paos,
            aux: &s.aux,
        })
        .collect();
    domains
        .pairs
        .par_iter()
        .enumerate()
        .map(|(p, &[i, j])| {
            let pair_paos = domains.pair_pao.row(p);
            let atoms = atoms_of(pair_paos, &orbitals.ao_atoms);
            let domain = orbitals.paos.domain(&atoms, thresholds.s_cut)?;
            if domain.paos != pair_paos {
                return Err(Error::numerical(format!(
                    "pair ({i}, {j}): the domain's PAOs are not the pair map's row"
                )));
            }
            let (d, m) = (domain.paos.len(), domain.len());
            let k_red = exchange_block(
                [i, j],
                &slabs[i],
                &slabs[j],
                pair_paos,
                domains.pair_aux.row(p),
                &orbitals.metric,
            )?;
            // Tᵀ K T: the exchange block in the quasi-canonical PAOs.
            let kt = matmul(&k_red, (d, d), false, &domain.transform, (d, m), false);
            let exchange = matmul(&domain.transform, (d, m), true, &kt, (d, m), false);
            let pno = pno::pair(
                &exchange,
                &domain.energies,
                orbitals.fock_diagonal[i],
                orbitals.fock_diagonal[j],
                i == j,
                thresholds.t_cut_pno,
            )?;
            let q = matmul(
                &domain.transform,
                (d, m),
                false,
                &pno.pnos.transform,
                (m, pno.pnos.len()),
                false,
            );
            Ok(PairState {
                pair: [i, j],
                pao_atoms: atoms.len(),
                aux_atoms: atoms_of(domains.pair_aux.row(p), &orbitals.aux_atoms).len(),
                domain,
                exchange,
                pno,
                q,
            })
        })
        .collect()
}

/// Step 7: the residual's equations over `states` ([`pair_states`]' of the
/// same `domains`), each pair's couplings of at least `thresholds.f_cut`
/// with their PNO–PNO overlaps.
#[must_use]
pub fn equations(
    orbitals: &Orbitals,
    domains: &Domains,
    states: &[PairState],
    thresholds: &Thresholds,
) -> Equations {
    let (n, nao) = (orbitals.n_lmo(), orbitals.nao());
    let fock = |a: usize, b: usize| orbitals.lmos.fock[a + b * n];
    let overlap = |p: usize, q: usize| -> Vec<f64> {
        let (a, b) = (&states[p], &states[q]);
        let (np, nq) = (a.domain.paos.len(), b.domain.paos.len());
        let mut block = Vec::with_capacity(np * nq);
        for &nu in &b.domain.paos {
            block.extend(
                a.domain
                    .paos
                    .iter()
                    .map(|&mu| orbitals.paos.overlap[mu + nu * nao]),
            );
        }
        let (mp, mq) = (a.pno.pnos.len(), b.pno.pnos.len());
        let sq = matmul(&block, (np, nq), false, &b.q, (nq, mq), false);
        matmul(&a.q, (np, mp), true, &sq, (np, mq), false)
    };
    let pairs: Vec<residual::Pair> = domains
        .pairs
        .par_iter()
        .enumerate()
        .map(|(p, &[i, j])| {
            // A coupling below f_cut is skipped by the residual; it is not
            // built either.
            let partners = |fixed: usize, skip: usize, f: &dyn Fn(usize) -> f64| {
                (0..n)
                    .filter(|&k| k != skip && f(k).abs() >= thresholds.f_cut)
                    .filter_map(|k| {
                        domains.pair(k, fixed).map(|q| Partner {
                            k,
                            pair: q,
                            overlap: overlap(p, q),
                        })
                    })
                    .collect()
            };
            residual::Pair {
                i,
                j,
                exchange: states[p].pno.exchange.clone(),
                energies: states[p].pno.pnos.energies.clone(),
                kj: partners(j, i, &|k| fock(i, k)),
                ik: partners(i, j, &|k| fock(k, j)),
            }
        })
        .collect();
    Equations {
        n_occupied: n,
        fock: orbitals.lmos.fock.clone(),
        pairs,
        f_cut: thresholds.f_cut,
    }
}

/// Step 9: the sums and the counts, from every stage's state; `timings`
/// is left at zero.
#[must_use]
pub fn assemble(
    orbitals: &Orbitals,
    pair_list: &PairList,
    transformed: &Transformed,
    states: &[PairState],
    equations: &Equations,
    solution: &Solution,
) -> Energy {
    let n = orbitals.n_lmo();
    let pair_energies: Vec<PairEnergy> = equations
        .pairs
        .iter()
        .zip(&solution.amplitudes)
        .zip(states)
        .map(|((pair, t), d)| PairEnergy {
            pair: [pair.i, pair.j],
            energy: pno::pair_energy(&pair.exchange, t, pair.len(), pair.i == pair.j),
            correction: d.pno.correction,
            pnos: pair.len(),
        })
        .collect();
    let kept = states.len().max(1) as f64;
    let mean = |f: &dyn Fn(&PairState) -> usize| states.iter().map(f).sum::<usize>() as f64 / kept;
    Energy {
        iterated: solution.energy,
        delta_e_pno: pair_energies.iter().map(|p| p.correction).sum(),
        delta_e_dip: pair_list.delta_e_dip,
        pairs_dropped: n * (n + 1) / 2 - states.len(),
        mean_pao_atoms: mean(&|d| d.pao_atoms),
        mean_aux_atoms: mean(&|d| d.aux_atoms),
        mean_pnos: mean(&|d| d.pno.pnos.len()),
        pairs: pair_energies,
        integrals: transformed.integrals,
        dense_integrals: transformed.dense_integrals,
        iterations: solution.iterations,
        timings: Timings::default(),
    }
}

/// The frozen-core DLPNO-MP2 correlation energy of `molecule` (over its own
/// DF-RHF, cc-pVDZ and cc-pVDZ-JKFIT) at `thresholds`: the stage
/// functions above, in order.
///
/// # Errors
///
/// A basis that cannot be read, and every module's numerical failure: the
/// SCF, Foster–Boys or the residual not converging, an
/// eigendecomposition, a local metric block that is not positive definite.
pub fn dlpno_mp2(molecule: &TestMolecule, thresholds: &Thresholds) -> Result<Energy> {
    let orbitals = orbitals(molecule)?;
    let mut timings = orbitals.timings;
    let mut clock = Clock::start();
    let pair_list = pairs(&orbitals, thresholds)?;
    timings.prescreen = clock.lap();
    let domains = domains(&orbitals, &pair_list.map, thresholds);
    timings.domains = clock.lap();
    let transformed = half_transform(&orbitals, &domains);
    timings.transform += clock.lap();
    let states = pair_states(&orbitals, &domains, &transformed, thresholds)?;
    timings.pairs = clock.lap();
    let equations = equations(&orbitals, &domains, &states, thresholds);
    timings.overlaps = clock.lap();
    let solution = residual::solve(&equations, &Solver::default())?;
    timings.residual = clock.lap();
    Ok(Energy {
        timings,
        ..assemble(
            &orbitals,
            &pair_list,
            &transformed,
            &states,
            &equations,
            &solution,
        )
    })
}

/// The distinct atoms of the functions `functions`, ascending.
fn atoms_of(functions: &[usize], atom_of: &[usize]) -> Vec<usize> {
    let mut atoms: Vec<usize> = functions.iter().map(|&f| atom_of[f]).collect();
    atoms.sort_unstable();
    atoms.dedup();
    atoms
}
