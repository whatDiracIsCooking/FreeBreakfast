//! The DLPNO-CCSD pipeline end to end (#5742; `../README.md`, "The
//! method, decided").
//!
//! 1. `fb_dlpno_mp2::energy::orbitals`: the DF-RHF, the LMOs, the PAOs;
//! 2. [`classify`]: the pairs' classes, the fine maps, domains and PNOs;
//! 3. [`transform_vv`]: `(μ̃ ν̃|K)` and `(i j|K)`;
//! 4. [`Equations::new`]: every pair's blocks, the singles spaces, the
//!    overlaps;
//! 5. [`Equations::solve`]: the amplitudes, each iteration dressing every
//!    pair and summing the residual's terms;
//! 6. the energy and its corrections, [`Energy`].
//!
//! [`dlpno_ccsd`] is all of it, [`correlate`] steps 2 to 6. `notes/energy.md`
//! is the account.

use std::time::{Duration, Instant};

use fb_core::error_handling::{Error, Result};
use fb_dlpno_mp2::energy::{self, Orbitals};
use fb_dlpno_mp2::molecules::TestMolecule;
use fb_dlpno_mp2::residual::extrapolate;
use rayon::prelude::*;

use crate::dress::{FockBlocks, SinglesSlab, coulomb, dress, singles_slabs};
use crate::linalg::{add, matmul, spin_summed};
use crate::pairs::{Pairs, classify};
use crate::pno_integrals::{Bases, PairBlocks, Source, Space, singles_space};
use crate::thresholds::CcsdThresholds;
use crate::transform_vv::{PairIntegrals, transform_vv};
use crate::{r1, r2_fock, r2_ladder, r2_ring};

/// The residual's norm at which the iteration stops.
const RESIDUAL_TOLERANCE: f64 = 1e-9;

/// The energy's change in the last update at which it stops, hartree.
const ENERGY_TOLERANCE: f64 = 1e-10;

/// The updates DIIS extrapolates over.
const DIIS: usize = 8;

/// The updates before the iteration is given up.
const MAX_ITERATIONS: usize = 60;

/// Every LMO's singles `t_i^a`, in its singles space, and every kept pair's
/// doubles `t_ij^ab` at `a + n b` in its own.
#[derive(Clone, Debug)]
pub struct Amplitudes {
    /// Per LMO.
    pub t1: Vec<Vec<f64>>,
    /// Per pair of [`Bases::pairs`]; a weak pair's never change.
    pub t2: Vec<Vec<f64>>,
}

/// The amplitude equations of one molecule at one set of thresholds:
/// everything that does not change with the iterations.
#[derive(Clone, Debug)]
pub struct Equations {
    /// The spaces and overlaps.
    pub bases: Bases,
    /// Whether each pair is strong.
    strong: Vec<bool>,
    /// Per pair, its undressed blocks and SCF Fock blocks.
    pairs: Vec<(PairBlocks, FockBlocks)>,
    /// Per LMO i, the diagonal pair's blocks in i's singles space.
    singles: Vec<(PairBlocks, FockBlocks)>,
    /// Per LMO i, `S^{i,k}` against LMO k's singles space, for every k of
    /// `singles[i]`'s occupied list, `n_i × n_k`.
    between_singles: Vec<Vec<Vec<f64>>>,
    /// The singles' slabs, for the Coulomb part of the dressing.
    slabs: Vec<SinglesSlab>,
    /// Each strong pair's `(ia|jb)`; empty for a weak one.
    exchange: Vec<Vec<f64>>,
    /// `F_ii`, hartree.
    fock_diagonal: Vec<f64>,
    /// The fitting functions of the molecule.
    naux: usize,
    f_cut: f64,
}

/// [`Equations::solve`]'s answer.
#[derive(Clone, Debug)]
pub struct Solution {
    /// The converged amplitudes.
    pub amplitudes: Amplitudes,
    /// The updates made.
    pub iterations: usize,
    /// The residual's norm there.
    pub residual: f64,
}

impl Equations {
    /// The equations of the classified `pairs`, from the fine pass's
    /// integrals and `like`.
    ///
    /// # Errors
    ///
    /// A singles space's eigendecomposition not converging, or a metric
    /// block that is not positive definite.
    pub fn new(
        orbitals: &Orbitals,
        pairs: &Pairs,
        like: &PairIntegrals,
        thresholds: &CcsdThresholds,
    ) -> Result<Equations> {
        let paos = &orbitals.paos;
        let source = Source {
            orbitals,
            half: &pairs.transformed,
            like,
        };
        let spaces = pairs
            .states
            .par_iter()
            .map(|s| Space::new(paos, s.domain.paos.clone(), s.q.clone()))
            .collect();
        let singles_cut = thresholds.singles_pno_scale * thresholds.mp2.t_cut_pno;
        let single: Vec<Space> = pairs
            .states
            .par_iter()
            .filter(|s| s.pair[0] == s.pair[1])
            .map(|s| singles_space(orbitals, s, singles_cut))
            .collect::<Result<_>>()?;
        let bases = Bases::new(paos, pairs.domains.pairs.clone(), spaces, single);

        let built = |p: usize, space: &Space| -> Result<(PairBlocks, FockBlocks)> {
            let aux = pairs.domains.pair_aux.row(p);
            let blocks = source.blocks(bases.pairs[p], space, &bases.occ[p], aux)?;
            let fock = FockBlocks::scf(&blocks, space, &orbitals.lmos.fock);
            Ok((blocks, fock))
        };
        let blocks: Vec<_> = (0..bases.pairs.len())
            .into_par_iter()
            .map(|p| built(p, &bases.pair[p]))
            .collect::<Result<_>>()?;
        let diagonal: Vec<usize> = (0..bases.pairs.len())
            .filter(|&p| bases.pairs[p][0] == bases.pairs[p][1])
            .collect();
        let singles: Vec<_> = diagonal
            .par_iter()
            .zip(&bases.single)
            .map(|(&p, space)| built(p, space))
            .collect::<Result<_>>()?;
        let between_singles = diagonal
            .par_iter()
            .zip(&bases.single)
            .map(|(&p, space)| {
                let with = |&k: &usize| space.overlap(&bases.single[k], paos);
                bases.occ[p].iter().map(with).collect()
            })
            .collect();
        let exchange = blocks
            .iter()
            .zip(&pairs.strong)
            .map(|((b, _), &strong)| if strong { b.exchange() } else { Vec::new() })
            .collect();
        Ok(Equations {
            strong: pairs.strong.clone(),
            pairs: blocks,
            singles,
            between_singles,
            slabs: singles_slabs(&source, &bases),
            exchange,
            fock_diagonal: orbitals.fock_diagonal.clone(),
            naux: orbitals.aux_atoms.len(),
            f_cut: thresholds.mp2.f_cut,
            bases,
        })
    }

    /// Both residuals at `t`: [`Amplitudes`]' shape, a weak pair's empty.
    #[must_use]
    pub fn residual(&self, t: &Amplitudes) -> Amplitudes {
        let bases = &self.bases;
        let x = coulomb(&self.slabs, &t.t1, self.naux);
        // Each pair's dressed blocks are read here once and dropped.
        struct Parts {
            fock: r2_fock::FockParts,
            ring: r2_ring::RingParts,
            singles: Vec<f64>,
            /// The strong pair's terms in its own space alone.
            own: Vec<f64>,
        }
        let parts: Vec<Parts> = self
            .pairs
            .par_iter()
            .enumerate()
            .map(|(p, (blocks, fock))| {
                let singles = bases.singles_in_pair(p, &t.t1);
                let (blocks, fock) = dress(blocks, fock, &singles, &x);
                let t_p = &t.t2[p];
                let mut own = Vec::new();
                if self.strong[p] {
                    own = r2_ladder::ladder_term(&blocks, t_p);
                    add(
                        &mut own,
                        1.0,
                        &r2_ring::exchange_part(bases, p, &blocks, &t.t2),
                    );
                }
                Parts {
                    fock: r2_fock::parts(&blocks, &fock, t_p),
                    ring: r2_ring::parts(&blocks),
                    singles: r1::parts(&blocks, &fock, t_p),
                    own,
                }
            })
            .collect();
        let (mut fock, mut ring, mut singles, mut own) = (vec![], vec![], vec![], vec![]);
        for part in parts {
            fock.push(part.fock);
            ring.push(part.ring);
            singles.push(part.singles);
            own.push(part.own);
        }
        let hole = r2_fock::hole_fock(bases, &fock);
        let t2 = own
            .into_par_iter()
            .enumerate()
            .map(|(p, mut r)| {
                if self.strong[p] {
                    let term = r2_fock::fock_term(bases, p, &fock, &hole, &t.t2, self.f_cut);
                    add(&mut r, 1.0, &term);
                    add(&mut r, 1.0, &r2_ring::ring_term(bases, p, &ring, &t.t2));
                }
                r
            })
            .collect();
        let t1 = self
            .singles
            .par_iter()
            .enumerate()
            .map(|(i, (blocks, fock))| {
                let n = blocks.n;
                let here: Vec<f64> = blocks
                    .occ
                    .iter()
                    .zip(&self.between_singles[i])
                    .flat_map(|(&k, s)| {
                        let m = t.t1[k].len();
                        matmul(s, (n, m), false, &t.t1[k], (m, 1), false)
                    })
                    .collect();
                let (_, f) = dress(blocks, fock, &here, &x);
                r1::singles_residual(bases, i, &singles, &f.vo[..n])
            })
            .collect();
        Amplitudes { t1, t2 }
    }

    /// Strong pair `p`'s energy `(2 − δ_ij) Σ_ab (t_ij^ab + t_i^a t_j^b)
    /// [2 (ia|jb) − (ib|ja)]`, hartree; zero for a weak pair.
    #[must_use]
    pub fn pair_energy(&self, p: usize, t: &Amplitudes) -> f64 {
        if !self.strong[p] {
            return 0.0;
        }
        let n = self.bases.pair[p].len();
        let [i, j] = self.pairs[p].0.ends;
        let singles = self.bases.singles_in_pair(p, &t.t1);
        let (t_i, t_j) = (&singles[n * i..][..n], &singles[n * j..][..n]);
        let l = spin_summed(&self.exchange[p], n);
        let pair = |(at, t): (usize, &f64)| (t + t_i[at % n] * t_j[at / n]) * l[at];
        let energy: f64 = t.t2[p].iter().enumerate().map(pair).sum();
        if i == j { energy } else { 2.0 * energy }
    }

    /// The strong pairs' energies summed, hartree.
    fn energy(&self, t: &Amplitudes) -> f64 {
        (0..self.strong.len()).map(|p| self.pair_energy(p, t)).sum()
    }

    /// `t` after one Jacobi update against `r`: each element over the
    /// diagonal of its Fock blocks.
    fn updated(&self, t: &Amplitudes, r: &Amplitudes) -> Amplitudes {
        let mut next = t.clone();
        let diagonal = |space: &Space| -> Vec<f64> {
            space
                .fock
                .iter()
                .step_by(space.len() + 1)
                .copied()
                .collect()
        };
        for (i, (t, r)) in next.t1.iter_mut().zip(&r.t1).enumerate() {
            let e = diagonal(&self.bases.single[i]);
            for ((t, r), e) in t.iter_mut().zip(r).zip(&e) {
                *t -= r / (e - self.fock_diagonal[i]);
            }
        }
        for (p, (t, r)) in next.t2.iter_mut().zip(&r.t2).enumerate() {
            let e = diagonal(&self.bases.pair[p]);
            let shift: f64 = self.bases.pairs[p]
                .map(|i| self.fock_diagonal[i])
                .iter()
                .sum();
            for (at, (t, r)) in t.iter_mut().zip(r).enumerate() {
                *t -= r / (e[at % e.len()] + e[at / e.len()] - shift);
            }
        }
        next
    }

    /// The amplitudes from `start`: Jacobi updates with DIIS over the
    /// singles and the strong pairs' doubles, until the residual's norm is
    /// at most 1e-9 and the energy's last change at most 1e-10 Eh.
    ///
    /// # Errors
    ///
    /// [`Error::max_iterations_exceeded`] after 60 updates.
    pub fn solve(&self, start: Amplitudes) -> Result<Solution> {
        let mut t = start;
        let mut energy = self.energy(&t);
        let mut change = f64::INFINITY;
        let mut history = Vec::new();
        let n_lmo = self.bases.n_lmo;
        for iterations in 0..MAX_ITERATIONS {
            let r = self.residual(&t);
            let square = |r: &[Vec<f64>]| r.iter().flatten().map(|x| x * x).sum::<f64>();
            let residual = (square(&r.t1) + square(&r.t2)).sqrt();
            if residual <= RESIDUAL_TOLERANCE && change <= ENERGY_TOLERANCE {
                return Ok(Solution {
                    amplitudes: t,
                    iterations,
                    residual,
                });
            }
            let next = self.updated(&t, &r);
            // The weak pairs' doubles are constants: an extrapolation, its
            // coefficients summing to one, would only round them.
            let blocks = |x: Amplitudes| -> Vec<Vec<f64>> {
                let strong = x.t2.into_iter().zip(&self.strong);
                let strong = strong.filter(|(_, s)| **s).map(|(x, _)| x);
                x.t1.into_iter().chain(strong).collect()
            };
            history.push((blocks(next), blocks(r)));
            if history.len() > DIIS {
                history.remove(0);
            }
            let mut new = extrapolate(&mut history).into_iter();
            t.t1 = new.by_ref().take(n_lmo).collect();
            for (x, _) in t.t2.iter_mut().zip(&self.strong).filter(|(_, s)| **s) {
                *x = new.next().unwrap_or_default();
            }
            let last = std::mem::replace(&mut energy, self.energy(&t));
            change = (energy - last).abs();
        }
        Err(Error::max_iterations_exceeded(format!(
            "the DLPNO-CCSD residual is above {RESIDUAL_TOLERANCE:e} after {MAX_ITERATIONS} updates"
        )))
    }
}

/// One kept pair of the energy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairEnergy {
    /// The pair `[i, j]`, `i ≤ j`, valence LMO indices.
    pub pair: [usize; 2],
    /// CCSD's, or for a weak pair SC-LMP2's.
    pub strong: bool,
    /// A strong pair's CCSD energy in its PNOs, a weak pair's fine SC-LMP2
    /// energy in its whole PAO domain, hartree.
    pub energy: f64,
    /// `ΔE_PNO(ij)` of a strong pair, hartree; zero for a weak one, whose
    /// energy is not truncated.
    pub correction: f64,
    /// Its PNOs.
    pub pnos: usize,
}

/// What the pipeline holds, bytes: each is a stored quantity's elements at
/// 8 bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Storage {
    /// The fine pass's `(i μ̃|K)` slabs.
    pub half: usize,
    /// `(μ̃ ν̃|K)`, packed.
    pub pao_pairs: usize,
    /// `(i j|K)`, packed.
    pub lmo_pairs: usize,
    /// Every pair's fitted blocks, the diagonal pairs' second set in the
    /// singles spaces with them.
    pub blocks: usize,
    /// Those blocks' metric factors.
    pub metrics: usize,
    /// The overlaps between spaces.
    pub overlaps: usize,
    /// The doubles of every kept pair.
    pub doubles: usize,
}

/// Each stage's wall time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Timings {
    /// The DF-RHF: no part of [`Timings::total`], as mp2's.
    pub scf: Duration,
    /// The LMOs, the PAOs, the differential overlaps, the metric.
    pub orbitals: Duration,
    /// Both SC-LMP2 passes.
    pub pairs: Duration,
    /// `(μ̃ ν̃|K)` and `(i j|K)`.
    pub transform: Duration,
    /// The pairs' blocks, the singles spaces, the overlaps.
    pub blocks: Duration,
    /// Every iteration.
    pub iterations: Duration,
}

impl Timings {
    /// The stages' sum, the SCF apart.
    #[must_use]
    pub fn total(&self) -> Duration {
        self.orbitals + self.pairs + self.transform + self.blocks + self.iterations
    }
}

/// The DLPNO-CCSD correlation energy and what the close-out tabulates.
/// Energies in hartree.
#[derive(Clone, Debug)]
pub struct Energy {
    /// `E_CCSD`: the strong pairs' CCSD energies in their PNOs.
    pub e_strong: f64,
    /// `E_weak`: the weak pairs' SC-LMP2 energies.
    pub e_weak: f64,
    /// `ΔE_PNO` of the strong pairs.
    pub delta_e_pno: f64,
    /// `ΔE_crude`, the pairs the crude pass dropped.
    pub delta_e_crude: f64,
    /// `ΔE_DIP`, the prescreened pairs.
    pub delta_e_dip: f64,
    /// Every kept pair, strong and weak.
    pub pairs: Vec<PairEnergy>,
    /// Pairs the crude pass dropped.
    pub pairs_dropped: usize,
    /// Pairs the dipole prescreening left out.
    pub pairs_prescreened: usize,
    /// Mean orbitals of an LMO's singles space.
    pub mean_singles: f64,
    /// Mean redundant PAOs of a kept pair's domain.
    pub mean_paos: f64,
    /// Mean fitting functions of a kept pair's domain.
    pub mean_aux: f64,
    /// The amplitude updates.
    pub iterations: usize,
    /// The residual's norm at the end.
    pub residual: f64,
    /// Each stage's wall time.
    pub timings: Timings,
    /// What it held.
    pub storage: Storage,
}

impl Energy {
    /// `E = E_CCSD + E_weak + ΔE_PNO + ΔE_crude + ΔE_DIP`.
    #[must_use]
    pub fn correlation(&self) -> f64 {
        self.e_strong + self.e_weak + self.delta_e_pno + self.delta_e_crude + self.delta_e_dip
    }

    /// The strong pairs, or the weak ones, counted.
    #[must_use]
    pub fn count(&self, strong: bool) -> usize {
        self.pairs.iter().filter(|p| p.strong == strong).count()
    }

    /// The mean PNOs of the strong pairs, or of the weak ones; zero when
    /// there is none.
    #[must_use]
    pub fn mean_pnos(&self, strong: bool) -> f64 {
        let of = self.pairs.iter().filter(|p| p.strong == strong);
        of.map(|p| p.pnos).sum::<usize>() as f64 / self.count(strong).max(1) as f64
    }
}

/// The frozen-core DLPNO-CCSD correlation energy of `molecule` (over its own
/// DF-RHF, cc-pVDZ and cc-pVDZ-JKFIT) at `thresholds`.
///
/// # Errors
///
/// A basis that cannot be read, and every stage's numerical failure: the
/// SCF, Foster–Boys or the amplitudes not converging, an eigendecomposition,
/// a metric block that is not positive definite.
pub fn dlpno_ccsd(molecule: &TestMolecule, thresholds: &CcsdThresholds) -> Result<Energy> {
    correlate(&energy::orbitals(molecule)?, thresholds)
}

/// [`dlpno_ccsd`] over orbitals already made: no threshold enters them, so a
/// sweep makes them once. Their own times are in the result's.
///
/// # Errors
///
/// As [`dlpno_ccsd`], past the orbitals.
pub fn correlate(orbitals: &Orbitals, thresholds: &CcsdThresholds) -> Result<Energy> {
    let made = &orbitals.timings;
    let mut timings = Timings {
        scf: made.scf,
        orbitals: made.localize + made.pao + made.doi + made.transform,
        ..Timings::default()
    };
    let mut clock = Instant::now();
    let mut lap = || std::mem::replace(&mut clock, Instant::now()).elapsed();

    let pairs = classify(orbitals, thresholds)?;
    timings.pairs = lap();
    let like = transform_vv(orbitals, &pairs.domains);
    timings.transform = lap();
    let slabs = &pairs.transformed.slabs;
    let mut storage = Storage {
        half: 8 * slabs.iter().map(|s| s.values.len()).sum::<usize>(),
        pao_pairs: 8 * like.pao.stored(),
        lmo_pairs: 8 * like.lmo.stored(),
        ..Storage::default()
    };
    let equations = Equations::new(orbitals, &pairs, &like, thresholds)?;
    drop(like);
    timings.blocks = lap();
    let start = Amplitudes {
        t1: equations
            .bases
            .single
            .iter()
            .map(|s| vec![0.0; s.len()])
            .collect(),
        t2: (0..pairs.states.len())
            .map(|p| pairs.amplitudes(orbitals, p))
            .collect(),
    };
    let solution = equations.solve(start)?;
    timings.iterations = lap();
    for (blocks, _) in equations.pairs.iter().chain(&equations.singles) {
        let [of, metric] = blocks.stored();
        storage.blocks += 8 * of;
        storage.metrics += 8 * metric;
    }
    let between = equations.between_singles.iter().flatten();
    storage.overlaps = 8 * (equations.bases.stored() + between.map(Vec::len).sum::<usize>());
    storage.doubles = 8 * solution.amplitudes.t2.iter().map(Vec::len).sum::<usize>();

    let kept: Vec<PairEnergy> = pairs
        .states
        .iter()
        .zip(&pairs.strong)
        .enumerate()
        .map(|(p, (state, &strong))| PairEnergy {
            pair: state.pair,
            strong,
            energy: if strong {
                equations.pair_energy(p, &solution.amplitudes)
            } else {
                state.pno.energy_pao
            },
            correction: if strong { state.pno.correction } else { 0.0 },
            pnos: state.pno.pnos.len(),
        })
        .collect();
    let mean = |sizes: &[usize]| sizes.iter().sum::<usize>() as f64 / sizes.len().max(1) as f64;
    let sizes = |f: &dyn Fn(usize) -> usize| (0..kept.len()).map(f).collect::<Vec<_>>();
    Ok(Energy {
        e_strong: kept.iter().filter(|p| p.strong).map(|p| p.energy).sum(),
        e_weak: pairs.e_weak(),
        delta_e_pno: pairs.delta_e_pno(),
        delta_e_crude: pairs.delta_e_crude(),
        delta_e_dip: pairs.delta_e_dip,
        pairs_dropped: pairs.dropped.len(),
        pairs_prescreened: pairs.prescreened.len(),
        mean_singles: mean(
            &equations
                .bases
                .single
                .iter()
                .map(Space::len)
                .collect::<Vec<_>>(),
        ),
        mean_paos: mean(&sizes(&|p| pairs.domains.pair_pao.row(p).len())),
        mean_aux: mean(&sizes(&|p| pairs.domains.pair_aux.row(p).len())),
        pairs: kept,
        iterations: solution.iterations,
        residual: solution.residual,
        timings,
        storage,
    })
}
