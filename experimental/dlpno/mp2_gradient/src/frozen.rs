//! The frozen-map energy `E_iterated + ΔE_PNO`, in an orbital stage and a
//! pair stage (#5751): the function the gradient differentiates
//! (`../README.md`, "What is differentiated").
//!
//! - [`Frozen::capture`]: everything discrete of one `dlpno_mp2` run, taken
//!   at the reference geometry.
//! - [`Integrals`]: what depends on the geometry x alone, evaluated at any
//!   x; one set serves every evaluation at that x.
//! - [`orbital_stage`]: `(x, C_core, C_val, F_ao)` to [`PairInputs`], the
//!   slabs `(i μ̃|K)`, the PAOs with `S̃` and `F̃`, `F_ij` and the metric.
//! - [`pair_stage`]: [`PairInputs`] to the energy, the converged amplitudes
//!   and every intermediate the backward pass reads.
//! - [`frozen_energy`]: the two in order.
//!
//! Every argument of either stage is free: no stage assumes C orthonormal,
//! C diagonalizing `F_ao`, or the pair stage's inputs coming from one set
//! of orbitals. The energy's `ΔE_DIP` is left out. `notes/frozen.md` is the
//! account.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_core::primitives::lower_index;
use fb_dlpno_mp2::domains::Domains;
use fb_dlpno_mp2::energy;
use fb_dlpno_mp2::eri3::Eri3;
use fb_dlpno_mp2::linalg::{inverse_sqrt, matmul, unpack_lower};
use fb_dlpno_mp2::local_fit::{self, exchange_block};
use fb_dlpno_mp2::localize::{Localized, Options, Start, dipole_integrals, localize_from_fock};
use fb_dlpno_mp2::molecules::{Golden, TestMolecule};
use fb_dlpno_mp2::pao::{Domain, Paos};
use fb_dlpno_mp2::pno;
use fb_dlpno_mp2::residual::{self, Equations, Partner, Solution, Solver};
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2::transform::{Slab, TransformMaps, transform};
use rayon::prelude::*;

/// The orbital stage's Foster–Boys tolerance, radians: far below the
/// `energy` module's 1e-10, so a finite difference sees the maximum and not
/// where the sweeps stopped.
pub const LOCALIZE_TOLERANCE: f64 = 1e-12;

/// One pair's discrete choices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrozenPair {
    /// The atoms of the pair's PAO domain, ascending.
    pub atoms: Vec<usize>,
    /// The domain's non-redundant PAOs: `s_cut`'s choice.
    pub rank: usize,
    /// The pair's PNOs: `t_cut_pno`'s choice.
    pub count: usize,
    /// The couplings `F_ik`, k ≠ i, as `(k, the pair {k, j})`: `f_cut`'s
    /// choice.
    pub kj: Vec<(usize, usize)>,
    /// The couplings `F_kj`, k ≠ j, as `(k, the pair {i, k})`.
    pub ik: Vec<(usize, usize)>,
}

/// Everything discrete of one `dlpno_mp2` run, the SCF it was made at, and
/// the two references the frozen energy keeps: the dipole origin and the
/// LMOs.
#[derive(Clone, Debug)]
pub struct Frozen {
    /// The run's own DF-RHF, `TestMolecule::computed`'s. The stages do not
    /// read it: it is the orbitals to evaluate them at for the run's energy.
    pub reference: Golden,
    /// Every sparse map and the pair list.
    pub domains: Domains,
    /// Each pair's choices, in the order of `domains.pairs`.
    pub pairs: Vec<FrozenPair>,
    /// The atom of each AO, and so of each PAO.
    pub ao_atoms: Vec<usize>,
    /// The dipoles' origin, the reference's centre of charge, bohr.
    pub origin: [f64; 3],
    /// The reference LMOs, `nao × n`: the localization's start elsewhere.
    pub lmos: Vec<f64>,
}

impl Frozen {
    /// The choices `dlpno_mp2(molecule, thresholds)` makes, from its own
    /// stages from its SCF up to the residual's equations.
    ///
    /// # Errors
    ///
    /// As `fb_dlpno_mp2::energy::dlpno_mp2`'s, but the residual's.
    pub fn capture(molecule: &TestMolecule, thresholds: &Thresholds) -> Result<Frozen> {
        let orbitals = energy::orbitals(molecule)?;
        let list = energy::pairs(&orbitals, thresholds)?;
        let domains = energy::domains(&orbitals, &list.map, thresholds);
        let slabs = energy::half_transform(&orbitals, &domains);
        let states = energy::pair_states(&orbitals, &domains, &slabs, thresholds)?;
        let equations = energy::equations(&orbitals, &domains, &states, thresholds);
        let partners = |list: &[Partner]| -> Vec<(usize, usize)> {
            list.iter().map(|p| (p.k, p.pair)).collect()
        };
        let pairs = states
            .iter()
            .zip(&equations.pairs)
            .map(|(state, pair)| {
                let mut atoms: Vec<usize> = state
                    .domain
                    .paos
                    .iter()
                    .map(|&mu| orbitals.ao_atoms[mu])
                    .collect();
                atoms.dedup();
                FrozenPair {
                    atoms,
                    rank: state.domain.len(),
                    count: state.pno.pnos.len(),
                    kj: partners(&pair.kj),
                    ik: partners(&pair.ik),
                }
            })
            .collect();
        Ok(Frozen {
            reference: orbitals.reference,
            domains,
            pairs,
            ao_atoms: orbitals.ao_atoms,
            origin: orbitals.lmos.origin,
            lmos: orbitals.lmos.coefficients,
        })
    }

    /// AOs, and so redundant PAOs.
    #[must_use]
    pub fn nao(&self) -> usize {
        self.ao_atoms.len()
    }

    /// The valence LMOs.
    #[must_use]
    pub fn n_lmo(&self) -> usize {
        self.domains.pair_list.n_rows()
    }

    /// The transformation's six maps.
    #[must_use]
    pub fn transform_maps(&self) -> TransformMaps<'_> {
        TransformMaps {
            aux_to_ao_lmo: &self.domains.aux_lmo_ao,
            aux_to_ao_pao: &self.domains.aux_pao_ao,
            aux_to_lmo: &self.domains.aux_lmo,
            lmo_to_ao: &self.domains.lmo_ao,
            pao_to_ao: &self.domains.pao_ao,
            lmo_to_pao_ext: &self.domains.ext_pao,
        }
    }
}

/// The integrals of one geometry: the energy's dependence on x. A field may
/// be replaced to perturb that integral alone.
#[derive(Clone, Debug)]
pub struct Integrals {
    /// The orbital basis, placed at x.
    pub basis: BasisSet,
    /// The fitting set, placed at x.
    pub aux: BasisSet,
    /// `(μν|K)`, computed where it is read, never stored.
    pub eri: Eri3,
    /// `S`, `nao × nao`, symmetric.
    pub overlap: Vec<f64>,
    /// The dipoles `⟨μ|(r − O)_x|ν⟩`: x, y, z, each `nao × nao`, symmetric.
    pub dipoles: Vec<f64>,
    /// The Coulomb metric `(K|L)`, packed lower triangle.
    pub metric: Vec<f64>,
}

impl Integrals {
    /// The integrals over `basis` and `aux`, both placed at the geometry
    /// and primitive-normalized as [`TestMolecule::basis`] gives them, the
    /// dipoles about `origin` ([`Frozen::origin`]).
    #[must_use]
    pub fn new(basis: BasisSet, aux: BasisSet, origin: [f64; 3]) -> Integrals {
        let nao = basis.nao_sphe() as usize;
        Integrals {
            eri: Eri3::new(&basis, &aux),
            overlap: unpack_lower(nao, &fb_integrals_host::s_overlap::overlap(&basis)),
            dipoles: dipole_integrals(&basis, origin),
            metric: fb_integrals_host::df_metric::metric(&aux),
            basis,
            aux,
        }
    }
}

/// The orbital stage's arguments beside the geometry's.
#[derive(Clone, Copy, Debug)]
pub struct OrbitalInputs<'a> {
    /// The frozen core orbitals, `nao × n_core`: they enter the PAOs alone.
    pub c_core: &'a [f64],
    /// The valence orbitals, `nao × n`, in any order, sign or mix.
    pub c_val: &'a [f64],
    /// The AO Fock matrix, `nao × nao`, symmetric.
    pub f_ao: &'a [f64],
}

/// The AO Fock matrix `F_ao = S C ε Cᵀ S` of an SCF's canonical orbitals,
/// `nao × nao`, symmetric to the bit.
#[must_use]
pub fn ao_fock(scf: &Golden) -> Vec<f64> {
    let (nao, nmo) = (scf.nao, scf.nmo);
    let sc = matmul(&scf.s, (nao, nao), false, &scf.c, (nao, nmo), false);
    let mut sc_eps = sc.clone();
    for (column, e) in sc_eps.chunks_exact_mut(nao).zip(&scf.mo_energy) {
        column.iter_mut().for_each(|x| *x *= e);
    }
    let f = matmul(&sc_eps, (nao, nmo), false, &sc, (nao, nmo), true);
    (0..nao * nao)
        .map(|at| 0.5 * (f[at] + f[at / nao + at % nao * nao]))
        .collect()
}

/// The pair stage's inputs. Each may be perturbed alone.
#[derive(Clone, Debug)]
pub struct PairInputs {
    /// `(i μ̃|K)`, one slab per LMO over [`Frozen`]'s maps.
    pub slabs: Vec<Slab>,
    /// The redundant PAOs, of which the pair stage reads `overlap` (`S̃`)
    /// and `fock` (`F̃`), each symmetric, but not `coefficients`.
    pub paos: Paos,
    /// `F_ij` in the LMOs, `n × n`, symmetric, hartree.
    pub fock: Vec<f64>,
    /// The Coulomb metric `(K|L)`, packed lower triangle.
    pub metric: Vec<f64>,
}

/// What [`orbital_stage`] returns.
#[derive(Clone, Debug)]
pub struct OrbitalStage {
    /// The converged localization of `C_val`: its `unitary` U, `C_loc = C_val
    /// U` and `F_ij`.
    pub localized: Localized,
    /// The pair stage's inputs: `P̃` is `inputs.paos.coefficients`.
    pub inputs: PairInputs,
}

/// The orbital stage: `C_val` localized from the reference LMOs, `F_ij`
/// and the redundant PAOs from `F_ao`, and the sparse transformation over
/// the frozen maps.
///
/// The start is `U₀ = A (AᵀA)^{-1/2}`, `A = C_valᵀ S C_loc,ref`, so the LMOs
/// keep the reference's order, signs and maximum whatever mix `C_val` is.
///
/// # Errors
///
/// `Error::numerical` if the localization does not reach
/// [`LOCALIZE_TOLERANCE`], `C_val` has lost a direction of the reference
/// LMOs' span, or a PAO has no norm left.
#[debug_requires(eq!(integrals.eri.nao(), frozen.nao()), "the integrals are over the frozen AOs")]
#[debug_requires(eq!(orbitals.c_core.len() % frozen.nao(), 0), "c_core is nao × n_core")]
#[debug_requires(eq!(orbitals.c_val.len(), frozen.nao() * frozen.n_lmo()), "c_val is nao × n")]
#[debug_requires(eq!(orbitals.f_ao.len(), frozen.nao() * frozen.nao()), "f_ao is nao × nao")]
pub fn orbital_stage(
    frozen: &Frozen,
    integrals: &Integrals,
    orbitals: &OrbitalInputs<'_>,
) -> Result<OrbitalStage> {
    let nao = frozen.nao();
    let start = carried(frozen, &integrals.overlap, orbitals.c_val)?;
    let localized = localize_from_fock(
        &integrals.dipoles,
        nao,
        orbitals.c_val,
        orbitals.f_ao,
        frozen.origin,
        &Options {
            tolerance: LOCALIZE_TOLERANCE,
            start: Start::Given(&start),
            ..Options::default()
        },
    )?;
    let c_occ = [orbitals.c_core, orbitals.c_val].concat();
    let paos = Paos::from_fock(
        &integrals.overlap,
        &c_occ,
        orbitals.f_ao,
        frozen.ao_atoms.clone(),
    )?;
    let slabs = transform(
        &integrals.eri,
        &integrals.basis,
        &integrals.aux,
        &localized.coefficients,
        &paos.coefficients,
        &frozen.transform_maps(),
    )
    .slabs;
    Ok(OrbitalStage {
        inputs: PairInputs {
            slabs,
            paos,
            fock: localized.fock.clone(),
            metric: integrals.metric.clone(),
        },
        localized,
    })
}

/// The reference LMOs' nearest orthogonal `U₀` in `c_val`:
/// `A (AᵀA)^{-1/2}`, `A = C_valᵀ S C_loc,ref`.
fn carried(frozen: &Frozen, overlap: &[f64], c_val: &[f64]) -> Result<Vec<f64>> {
    let (nao, n) = (frozen.nao(), frozen.n_lmo());
    let sl = matmul(overlap, (nao, nao), false, &frozen.lmos, (nao, n), false);
    let a = matmul(c_val, (nao, n), true, &sl, (nao, n), false);
    let gram = matmul(&a, (n, n), true, &a, (n, n), false);
    Ok(matmul(
        &a,
        (n, n),
        false,
        &inverse_sqrt(&gram, n)?,
        (n, n),
        false,
    ))
}

/// One pair's intermediates. "The PAOs" are its domain's `m =
/// domain.len()` quasi-canonical non-redundant ones, `d =
/// domain.paos.len()` the redundant.
#[derive(Clone, Debug)]
pub struct PairState {
    /// The domain at its rank: `T_D`, `d × m`, and the PAOs' energies.
    pub domain: Domain,
    /// `K^ij` in the redundant PAOs, the local fit's result, `d × d`.
    pub fitted: Vec<f64>,
    /// `T_Dᵀ K^ij T_D`, `K^ij` in the PAOs, `m × m`.
    pub exchange: Vec<f64>,
    /// The PNOs at their count with both sets of occupations, `K^ij` in
    /// them, and `ΔE_PNO(ij)`.
    pub pno: pno::Pair,
    /// `Q = T_D d`, `d × pno.pnos.len()`: the PNOs in the redundant PAOs.
    pub q: Vec<f64>,
}

/// What [`pair_stage`] returns; every list in the order of
/// `Frozen::domains.pairs`.
#[derive(Clone, Debug)]
pub struct PairStage {
    /// Each pair's domain, exchange block and PNOs.
    pub pairs: Vec<PairState>,
    /// The residual's equations at `f_cut = 0` over the frozen partner
    /// lists: `F_ij`, the PNOs' exchange and energies, the partners'
    /// overlaps.
    pub equations: Equations,
    /// The converged amplitudes in the PNOs, and `E_iterated` as `energy`.
    pub solution: Solution,
    /// `ΔE_PNO`, hartree.
    pub delta_e_pno: f64,
}

impl PairStage {
    /// The frozen energy `E_iterated + ΔE_PNO`, hartree.
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.solution.energy + self.delta_e_pno
    }
}

/// The pair stage: per pair the domain at its rank, the local fit and the
/// PNOs at their count, then the partners' overlaps and the residual
/// iterated until its largest element is at most `tolerance` (hartree).
///
/// No threshold is read: the result is a smooth function of `inputs` as
/// long as no pair's occupations, and no domain's overlap eigenvalues, meet
/// across the frozen cut. How large a step is small, by input, is in
/// `notes/frozen.md`, "Differencing it"; what `tolerance` leaves in the
/// energy is first order in it ("The residual's tolerance").
///
/// # Errors
///
/// An eigendecomposition or the residual not converging, or a local metric
/// block that is not positive definite.
#[debug_requires(eq!(inputs.slabs.len(), frozen.n_lmo()), "one slab per LMO")]
#[debug_requires(eq!(inputs.paos.nao, frozen.nao()), "the PAOs are the frozen ones")]
#[debug_requires(eq!(inputs.fock.len(), frozen.n_lmo() * frozen.n_lmo()), "fock is n × n")]
#[debug_requires(
    eq!(inputs.metric.len(), lower_index(frozen.domains.ext_aux.n_cols(), 0)),
    "metric is the packed triangle over the fitting set"
)]
pub fn pair_stage(frozen: &Frozen, inputs: &PairInputs, tolerance: f64) -> Result<PairStage> {
    let slabs: Vec<local_fit::Slab<'_>> = inputs
        .slabs
        .iter()
        .map(|s| local_fit::Slab {
            values: &s.values,
            paos: &s.paos,
            aux: &s.aux,
        })
        .collect();
    let pairs: Vec<PairState> = (0..frozen.pairs.len())
        .into_par_iter()
        .map(|p| pair_state(frozen, inputs, &slabs, p))
        .collect::<Result<_>>()?;
    let equations = Equations {
        n_occupied: frozen.n_lmo(),
        fock: inputs.fock.clone(),
        pairs: (0..pairs.len())
            .into_par_iter()
            .map(|p| coupled(frozen, &inputs.paos, &pairs, p))
            .collect(),
        f_cut: 0.0,
    };
    let solution = residual::solve(
        &equations,
        &Solver {
            tolerance,
            ..Solver::default()
        },
    )?;
    Ok(PairStage {
        delta_e_pno: pairs.iter().map(|p| p.pno.correction).sum(),
        pairs,
        equations,
        solution,
    })
}

/// Pair `p` up to its PNOs.
fn pair_state(
    frozen: &Frozen,
    inputs: &PairInputs,
    slabs: &[local_fit::Slab<'_>],
    p: usize,
) -> Result<PairState> {
    let (choice, [i, j]) = (&frozen.pairs[p], frozen.domains.pairs[p]);
    let n = frozen.n_lmo();
    let domain = inputs.paos.domain_at_rank(&choice.atoms, choice.rank)?;
    let (d, m) = (domain.paos.len(), domain.len());
    let fitted = exchange_block(
        [i, j],
        &slabs[i],
        &slabs[j],
        &domain.paos,
        frozen.domains.pair_aux.row(p),
        &inputs.metric,
    )?;
    let kt = matmul(&fitted, (d, d), false, &domain.transform, (d, m), false);
    let exchange = matmul(&domain.transform, (d, m), true, &kt, (d, m), false);
    let pno = pno::pair_at_count(
        &exchange,
        &domain.energies,
        inputs.fock[i + i * n],
        inputs.fock[j + j * n],
        i == j,
        choice.count,
    )?;
    let q = matmul(
        &domain.transform,
        (d, m),
        false,
        &pno.pnos.transform,
        (m, choice.count),
        false,
    );
    Ok(PairState {
        domain,
        fitted,
        exchange,
        pno,
        q,
    })
}

/// Pair `p`'s residual inputs: its PNO-basis arrays and its frozen
/// partners, each with `S^{ij,kl} = Q^ijᵀ S̃ Q^kl`.
fn coupled(frozen: &Frozen, paos: &Paos, pairs: &[PairState], p: usize) -> residual::Pair {
    let a = &pairs[p];
    let (np, mp) = (a.domain.paos.len(), a.pno.pnos.len());
    let partners = |list: &[(usize, usize)]| {
        list.iter()
            .map(|&(k, pair)| {
                let b = &pairs[pair];
                let (nq, mq) = (b.domain.paos.len(), b.pno.pnos.len());
                let mut block = Vec::with_capacity(np * nq);
                for &nu in &b.domain.paos {
                    let column = &paos.overlap[nu * paos.nao..(nu + 1) * paos.nao];
                    block.extend(a.domain.paos.iter().map(|&mu| column[mu]));
                }
                let sq = matmul(&block, (np, nq), false, &b.q, (nq, mq), false);
                Partner {
                    k,
                    pair,
                    overlap: matmul(&a.q, (np, mp), true, &sq, (np, mq), false),
                }
            })
            .collect()
    };
    let [i, j] = frozen.domains.pairs[p];
    residual::Pair {
        i,
        j,
        exchange: a.pno.exchange.clone(),
        energies: a.pno.pnos.energies.clone(),
        kj: partners(&frozen.pairs[p].kj),
        ik: partners(&frozen.pairs[p].ik),
    }
}

/// The frozen energy `E_iterated + ΔE_PNO`, hartree, at `integrals`'
/// geometry and `orbitals`: [`pair_stage`] of [`orbital_stage`], the
/// residual to `tolerance`.
///
/// # Errors
///
/// As the two stages.
pub fn frozen_energy(
    frozen: &Frozen,
    integrals: &Integrals,
    orbitals: &OrbitalInputs<'_>,
    tolerance: f64,
) -> Result<f64> {
    let stage = orbital_stage(frozen, integrals, orbitals)?;
    Ok(pair_stage(frozen, &stage.inputs, tolerance)?.energy())
}
