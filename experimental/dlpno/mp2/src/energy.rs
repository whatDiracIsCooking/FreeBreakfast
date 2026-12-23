//! The DLPNO-MP2 pipeline end to end (#5534; `../README.md`, "The
//! pipeline"): [`dlpno_mp2`] calls the modules in order and adds nothing
//! of its own but that order, the adapters between their surfaces and the
//! sums.
//!
//! 1. C and ε from the molecule's golden; [`localize`] the valence
//!    orbitals (the LMOs, their centroids and `F_ij`);
//! 2. [`Paos::new`], the redundant PAOs; [`doi`] `DOI(i, μ̃)` and
//!    `DOI(i, j)` on [`doi::grid`];
//! 3. [`prescreen`]: the pair list and `ΔE_DIP`;
//! 4. [`Domains::new`]: every map, at that pair list;
//! 5. [`transform()`]: the `(i μ̃|K)` slabs;
//! 6. per pair, on rayon: the pair domain's quasi-canonical PAOs
//!    ([`Paos::domain`]), `K^ij` ([`exchange_block`]) carried to them, the
//!    PNOs, their energies and `ΔE_PNO(ij)` ([`pno::pair`]);
//! 7. the PNO–PNO overlaps `S^{ij,kl} = Q^ijᵀ S̃ Q^kl` of the coupled
//!    pairs, `Q^ij` the pair's PNOs in its redundant PAOs;
//! 8. [`residual::solve`];
//! 9. `E = E_iterated + ΔE_PNO + ΔE_DIP` ([`Energy::correlation`]).
//!
//! `notes/energy.md` is the account.

use std::time::{Duration, Instant};

use fb_core::error_handling::{Error, Result};
use rayon::prelude::*;

use crate::doi::{self, doi};
use crate::domains::{Domains, Inputs};
use crate::eri3::Eri3;
use crate::linalg::matmul;
use crate::local_fit::{self, exchange_block};
use crate::localize::{self, charge_center, dipole_integrals, localize};
use crate::molecules::TestMolecule;
use crate::pao::{Paos, ao_atoms};
use crate::pno;
use crate::prescreen::{self, Lmos};
use crate::residual::{self, Equations, Partner, Solver};
use crate::thresholds::Thresholds;
use crate::transform::{TransformMaps, transform};

/// Wall time of each stage of [`dlpno_mp2`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Timings {
    /// Reading the golden and the bases, Foster–Boys.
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
    /// Every stage summed.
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

/// One pair after step 6: its redundant PAOs, its PNOs in them, and the
/// residual's inputs.
struct PairData {
    paos: Vec<usize>,
    /// `Q = T d`, `paos.len() × n_pno`: the PNOs in the redundant PAOs.
    q: Vec<f64>,
    pno: pno::Pair,
    aux_atoms: usize,
    pao_atoms: usize,
}

/// The frozen-core DLPNO-MP2 correlation energy of `molecule` (its golden
/// reference, cc-pVDZ and cc-pVDZ-JKFIT) at `thresholds`.
///
/// # Errors
///
/// A golden or basis that cannot be read, and every module's numerical
/// failure: Foster–Boys or the residual not converging, an
/// eigendecomposition, a local metric block that is not positive definite.
pub fn dlpno_mp2(molecule: &TestMolecule, thresholds: &Thresholds) -> Result<Energy> {
    let mut timings = Timings::default();
    let mut clock = Instant::now();
    let mut lap = |slot: &mut Duration| {
        let now = Instant::now();
        *slot = now - clock;
        clock = now;
    };

    // 1. The reference and the LMOs.
    let golden = molecule.golden()?;
    let basis = molecule.basis()?;
    let aux = molecule.aux_basis()?;
    let nao = golden.nao;
    let n = golden.n_valence();
    let origin = charge_center(&molecule.molecule);
    let dipoles = dipole_integrals(&basis, origin);
    let lmos = localize(
        &dipoles,
        nao,
        golden.valence(),
        golden.valence_energies(),
        origin,
        &localize::Options::default(),
    )?;
    let fock_diagonal: Vec<f64> = (0..n).map(|i| lmos.fock[i + i * n]).collect();
    lap(&mut timings.localize);

    // 2. The PAOs and the differential overlaps.
    let ao_atom = ao_atoms(&basis);
    let aux_atom = ao_atoms(&aux);
    let natoms = basis.natoms() as usize;
    let paos = Paos::new(
        &golden.s,
        &golden.c,
        &golden.mo_energy,
        golden.n_occupied,
        ao_atom.clone(),
    )?;
    lap(&mut timings.pao);
    let grid = doi::grid(&molecule.molecule)?;
    let doi_pao = doi(
        &basis,
        &grid.points,
        &grid.weights,
        &paos.coefficients,
        &lmos.coefficients,
    );
    let doi_lmo = doi(
        &basis,
        &grid.points,
        &grid.weights,
        &lmos.coefficients,
        &lmos.coefficients,
    );
    lap(&mut timings.doi);

    // 3. The pair list.
    let orbitals = prescreen::orbitals(
        &Lmos {
            coefficients: &lmos.coefficients,
            centroids: &lmos.centroids,
            fock: &fock_diagonal,
        },
        &dipoles,
        &paos,
        &doi_pao,
        natoms,
        thresholds,
    )?;
    let pair_list = prescreen::pair_list(&orbitals, &doi_lmo, thresholds);
    lap(&mut timings.prescreen);

    // 4. Every map.
    let domains = Domains::new(
        &Inputs {
            nao,
            n_occ: n,
            n_atoms: natoms,
            lmo: &lmos.coefficients,
            pao: &paos.coefficients,
            overlap: &golden.s,
            doi: &doi_pao,
            pair_list: &pair_list.map,
            ao_atoms: &ao_atom,
            aux_atoms: &aux_atom,
        },
        thresholds,
    );
    lap(&mut timings.domains);

    // 5. (i μ̃|K).
    let eri = Eri3::new(&basis, &aux);
    let metric = fb_integrals_host::df_metric::metric(&aux);
    let transformed = transform(
        &eri,
        &basis,
        &aux,
        &lmos.coefficients,
        &paos.coefficients,
        &TransformMaps {
            aux_to_ao_lmo: &domains.aux_lmo_ao,
            aux_to_ao_pao: &domains.aux_pao_ao,
            aux_to_lmo: &domains.aux_lmo,
            lmo_to_ao: &domains.lmo_ao,
            pao_to_ao: &domains.pao_ao,
            lmo_to_pao_ext: &domains.ext_pao,
        },
    );
    let slabs: Vec<local_fit::Slab<'_>> = transformed
        .slabs
        .iter()
        .map(|s| local_fit::Slab {
            values: &s.values,
            paos: &s.paos,
            aux: &s.aux,
        })
        .collect();
    lap(&mut timings.transform);

    // 6. Per pair: quasi-canonical PAOs, K^ij, PNOs.
    let data: Vec<PairData> = domains
        .pairs
        .par_iter()
        .enumerate()
        .map(|(p, &[i, j])| {
            let pair_paos = domains.pair_pao.row(p);
            let atoms = atoms_of(pair_paos, &ao_atom);
            let domain = paos.domain(&atoms, thresholds.s_cut)?;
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
                &metric,
            )?;
            // Tᵀ K T: the exchange block in the quasi-canonical PAOs.
            let kt = matmul(&k_red, (d, d), false, &domain.transform, (d, m), false);
            let k = matmul(&domain.transform, (d, m), true, &kt, (d, m), false);
            let pair = pno::pair(
                &k,
                &domain.energies,
                fock_diagonal[i],
                fock_diagonal[j],
                i == j,
                thresholds.t_cut_pno,
            )?;
            let q = matmul(
                &domain.transform,
                (d, m),
                false,
                &pair.pnos.transform,
                (m, pair.pnos.len()),
                false,
            );
            Ok(PairData {
                pao_atoms: atoms.len(),
                aux_atoms: atoms_of(domains.pair_aux.row(p), &aux_atom).len(),
                paos: domain.paos,
                q,
                pno: pair,
            })
        })
        .collect::<Result<_>>()?;
    lap(&mut timings.pairs);

    // 7. The couplings and their PNO–PNO overlaps.
    let fock = |a: usize, b: usize| lmos.fock[a + b * n];
    let overlap = |p: usize, q: usize| -> Vec<f64> {
        let (a, b) = (&data[p], &data[q]);
        let (np, nq) = (a.paos.len(), b.paos.len());
        let mut block = Vec::with_capacity(np * nq);
        for &nu in &b.paos {
            block.extend(a.paos.iter().map(|&mu| paos.overlap[mu + nu * nao]));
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
                exchange: data[p].pno.exchange.clone(),
                energies: data[p].pno.pnos.energies.clone(),
                kj: partners(j, i, &|k| fock(i, k)),
                ik: partners(i, j, &|k| fock(k, j)),
            }
        })
        .collect();
    let equations = Equations {
        n_occupied: n,
        fock: lmos.fock.clone(),
        pairs,
        f_cut: thresholds.f_cut,
    };
    lap(&mut timings.overlaps);

    // 8. Iterate.
    let solution = residual::solve(&equations, &Solver::default())?;
    lap(&mut timings.residual);

    // 9. The sums.
    let pair_energies: Vec<PairEnergy> = equations
        .pairs
        .iter()
        .zip(&solution.amplitudes)
        .zip(&data)
        .map(|((pair, t), d)| PairEnergy {
            pair: [pair.i, pair.j],
            energy: pno::pair_energy(&pair.exchange, t, pair.len(), pair.i == pair.j),
            correction: d.pno.correction,
            pnos: pair.len(),
        })
        .collect();
    let kept = data.len().max(1) as f64;
    let mean = |f: &dyn Fn(&PairData) -> usize| data.iter().map(f).sum::<usize>() as f64 / kept;
    Ok(Energy {
        iterated: solution.energy,
        delta_e_pno: pair_energies.iter().map(|p| p.correction).sum(),
        delta_e_dip: pair_list.delta_e_dip,
        pairs_dropped: n * (n + 1) / 2 - data.len(),
        mean_pao_atoms: mean(&|d| d.pao_atoms),
        mean_aux_atoms: mean(&|d| d.aux_atoms),
        mean_pnos: mean(&|d| d.pno.pnos.len()),
        pairs: pair_energies,
        integrals: transformed.integrals,
        dense_integrals: transformed.dense_integrals,
        iterations: solution.iterations,
        timings,
    })
}

/// The distinct atoms of the functions `functions`, ascending.
fn atoms_of(functions: &[usize], atom_of: &[usize]) -> Vec<usize> {
    let mut atoms: Vec<usize> = functions.iter().map(|&f| atom_of[f]).collect();
    atoms.sort_unstable();
    atoms.dedup();
    atoms
}
