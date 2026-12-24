//! The dropped pairs' energy `ΔE_crude` and its derivative (#6219;
//! `../README.md`, "The dropped pairs").
//!
//! A pair the crude pass drops keeps its semicanonical MP2 energy in the
//! whole PAO domain of the **crude** maps: no PNO and no coupling, so nothing
//! to solve. That is a frozen MP2 problem of its own, over `../mp2_gradient`'s
//! [`Frozen`]:
//!
//! - [`choices`]: the crude maps, with the dropped pairs alone;
//! - [`crude_energy`]: that crate's two stages there, and the sum;
//! - [`crude_adjoint`]: the same backwards, to the [`FrozenAdjoint`] the rest
//!   of the frozen energy's is added to.
//!
//! With no pair dropped the last two compute nothing and return zeros.
//! `notes/crude.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::linalg::{add, matmul};
use fb_dlpno_ccsd::pairs::Pairs;
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_mp2::domains::Domains;
use fb_dlpno_mp2::energy::Orbitals;
use fb_dlpno_mp2::local_fit::Slab;
use fb_dlpno_mp2::sparse_map::SparseMap;
use fb_dlpno_mp2_gradient::frozen::{
    Frozen, FrozenPair, Integrals, OrbitalInputs, PairInputs, PairState, orbital_stage, pair_stage,
};
use fb_dlpno_mp2_gradient::local_fit::{FitAdjoint, exchange_block_adjoint};
use fb_dlpno_mp2_gradient::orbitals::{FrozenAdjoint, orbitals_adjoint};
use fb_dlpno_mp2_gradient::pairs::ASYMMETRY;
use fb_dlpno_mp2_gradient::pao::{PaosAdjoint, invariant_domain_adjoint};
use fb_dlpno_mp2_gradient::pno::{Input, InputAdjoint};
use fb_host_scf::three_center::pair_count;
use rayon::prelude::*;

use crate::pno::pao_energy;

/// The dropped pairs' frozen problem: the crude pass's maps as they were
/// built, over every pair it saw, with `domains.pairs`, its two pair maps and
/// the choices cut to the pairs of `pairs.dropped`. A pair keeps its domain's
/// rank and no PNO.
///
/// `pairs` is what `classify` made of `orbitals` at `thresholds`.
///
/// # Errors
///
/// A domain's eigendecomposition not converging.
pub fn choices(orbitals: &Orbitals, pairs: &Pairs, thresholds: &CcsdThresholds) -> Result<Frozen> {
    let crude = &pairs.crude;
    let rows: Vec<usize> = pairs
        .dropped
        .iter()
        .map(|d| {
            crude
                .pair(d.pair[0], d.pair[1])
                .expect("a dropped pair is one of the crude pass's")
        })
        .collect();
    let cut = |map: &SparseMap| {
        let lists: Vec<&[usize]> = rows.iter().map(|&p| map.row(p)).collect();
        SparseMap::from_lists(map.n_cols(), &lists)
    };
    let domains = Domains {
        pairs: pairs.dropped.iter().map(|d| d.pair).collect(),
        pair_pao: cut(&crude.pair_pao),
        pair_aux: cut(&crude.pair_aux),
        ..crude.clone()
    };
    let s_cut = thresholds.crude().s_cut;
    let choices = rows
        .par_iter()
        .map(|&p| {
            let of = |&mu: &usize| orbitals.ao_atoms[mu];
            let mut atoms: Vec<usize> = crude.pair_pao.row(p).iter().map(of).collect();
            atoms.dedup();
            Ok(FrozenPair {
                rank: orbitals.paos.domain(&atoms, s_cut)?.len(),
                atoms,
                count: 0,
                kj: Vec::new(),
                ik: Vec::new(),
            })
        })
        .collect::<Result<_>>()?;
    Ok(Frozen {
        reference: orbitals.reference.clone(),
        domains,
        pairs: choices,
        ao_atoms: orbitals.ao_atoms.clone(),
        origin: orbitals.lmos.origin,
        lmos: orbitals.lmos.coefficients.clone(),
    })
}

/// `ΔE_crude` of [`choices`]' `frozen`, hartree, at `integrals`' geometry and
/// `orbitals`; zero, with nothing computed, when no pair was dropped.
///
/// # Errors
///
/// As `mp2_gradient::frozen`'s two stages.
pub fn crude_energy(
    frozen: &Frozen,
    integrals: &Integrals,
    orbitals: &OrbitalInputs<'_>,
) -> Result<f64> {
    if frozen.pairs.is_empty() {
        return Ok(0.0);
    }
    let stage = orbital_stage(frozen, integrals, orbitals)?;
    Ok(energy(&states(frozen, &stage.inputs)?))
}

/// Every pair's domain, fit and whole-domain energy: `mp2_gradient`'s pair
/// stage, asked for no residual.
fn states(frozen: &Frozen, inputs: &PairInputs) -> Result<Vec<PairState>> {
    Ok(pair_stage(frozen, inputs, f64::INFINITY)?.pairs)
}

fn energy(states: &[PairState]) -> f64 {
    states.iter().map(|s| s.pno.energy_pao).sum()
}

/// [`crude_adjoint`]'s answer.
#[derive(Clone, Debug)]
pub struct CrudePass {
    /// `ΔE_crude`, hartree.
    pub energy: f64,
    /// The adjoints of its arguments.
    pub adjoint: FrozenAdjoint,
    /// The largest of what `pao::invariant_domain_adjoint` returned over the
    /// pairs, at most [`ASYMMETRY`].
    pub asymmetry: f64,
}

/// `ΔE_crude` and its whole derivative: [`crude_energy`] forwards, then per
/// pair the energy's partials ([`pao_energy`]), its domain's and its local
/// fit's adjoints, and `mp2_gradient::orbitals::orbitals_adjoint`.
///
/// # Errors
///
/// As [`crude_energy`] and `orbitals_adjoint`, and [`Error::numerical`],
/// naming the pair or the domain: an overlap eigenvalue degenerate across its
/// frozen cut, or a domain's rotation above [`ASYMMETRY`].
pub fn crude_adjoint(
    frozen: &Frozen,
    integrals: &Integrals,
    orbitals: &OrbitalInputs<'_>,
) -> Result<CrudePass> {
    if frozen.pairs.is_empty() {
        return Ok(CrudePass {
            energy: 0.0,
            adjoint: zeros(integrals, orbitals),
            asymmetry: 0.0,
        });
    }
    let stage = orbital_stage(frozen, integrals, orbitals)?;
    let states = states(frozen, &stage.inputs)?;
    let bar = pairs_adjoint(frozen, &stage.inputs, &states)?;
    Ok(CrudePass {
        energy: energy(&states),
        adjoint: orbitals_adjoint(
            frozen, integrals, orbitals, &stage, bar.fit, bar.paos, &bar.fock,
        )?,
        asymmetry: bar.asymmetry,
    })
}

fn zeros(integrals: &Integrals, orbitals: &OrbitalInputs<'_>) -> FrozenAdjoint {
    let nn = orbitals.f_ao.len();
    FrozenAdjoint {
        c_core: vec![0.0; orbitals.c_core.len()],
        c_val: vec![0.0; orbitals.c_val.len()],
        f_ao: vec![0.0; nn],
        overlap: vec![0.0; nn],
        dipoles: vec![0.0; 3 * nn],
        gamma: vec![0.0; pair_count(integrals.eri.nao()) * integrals.eri.naux()],
        metric: vec![0.0; integrals.metric.len()],
    }
}

/// The adjoints of [`PairInputs`].
struct InputsAdjoint {
    fit: FitAdjoint,
    paos: PaosAdjoint,
    fock: Vec<f64>,
    asymmetry: f64,
}

/// The pairs' energies backwards to `inputs`. One accumulator per thread,
/// each over every `tasks`-th pair, so a rerun is the same to the bit.
#[debug_requires(eq!(states.len(), frozen.pairs.len()), "each pair has its state")]
fn pairs_adjoint(
    frozen: &Frozen,
    inputs: &PairInputs,
    states: &[PairState],
) -> Result<InputsAdjoint> {
    let slabs: Vec<Slab<'_>> = inputs
        .slabs
        .iter()
        .map(|s| Slab {
            values: &s.values,
            paos: &s.paos,
            aux: &s.aux,
        })
        .collect();
    let tasks = rayon::current_num_threads().clamp(1, states.len());
    let parts: Vec<InputsAdjoint> = (0..tasks)
        .into_par_iter()
        .map(|first| {
            let mut out = InputsAdjoint {
                fit: FitAdjoint::zeros(&slabs, inputs.metric.len()),
                paos: PaosAdjoint::zeros(frozen.nao()),
                fock: vec![0.0; inputs.fock.len()],
                asymmetry: 0.0,
            };
            for p in (first..states.len()).step_by(tasks) {
                pair_adjoint(frozen, inputs, &slabs, p, &states[p], &mut out)?;
            }
            Ok(out)
        })
        .collect::<Result<_>>()?;
    let mut parts = parts.into_iter();
    let mut total = parts.next().expect("there is at least one task");
    for part in parts {
        for (x, y) in total.fit.slabs.iter_mut().zip(&part.fit.slabs) {
            add(x, 1.0, y);
        }
        add(&mut total.fit.metric, 1.0, &part.fit.metric);
        add(&mut total.paos.overlap, 1.0, &part.paos.overlap);
        add(&mut total.paos.fock, 1.0, &part.paos.fock);
        add(&mut total.fock, 1.0, &part.fock);
        total.asymmetry = total.asymmetry.max(part.asymmetry);
    }
    Ok(total)
}

/// Pair `p`'s energy backwards, into `out`.
fn pair_adjoint(
    frozen: &Frozen,
    inputs: &PairInputs,
    slabs: &[Slab<'_>],
    p: usize,
    state: &PairState,
    out: &mut InputsAdjoint,
) -> Result<()> {
    let (pair @ [i, j], n) = (frozen.domains.pairs[p], frozen.n_lmo());
    let domain = &state.domain;
    let (d, m) = (domain.paos.len(), domain.len());
    let mut bar = InputAdjoint::zeros(m);
    pao_energy(
        &Input {
            pair,
            exchange: &state.exchange,
            energies: &domain.energies,
            f_ii: inputs.fock[i * (n + 1)],
            f_jj: inputs.fock[j * (n + 1)],
        },
        &mut bar,
    );
    out.fock[i * (n + 1)] += bar.f_ii;
    out.fock[j * (n + 1)] += bar.f_jj;

    // k = T_Dᵀ K T_D: T̄_D = K T_D k̄ᵀ + Kᵀ T_D k̄ and K̄ = T_D k̄ T_Dᵀ.
    let (t, k) = (&domain.transform, &state.fitted);
    let t_k = matmul(t, (d, m), false, &bar.exchange, (m, m), false);
    let t_kt = matmul(t, (d, m), false, &bar.exchange, (m, m), true);
    let mut t_bar = matmul(k, (d, d), false, &t_kt, (d, m), false);
    add(
        &mut t_bar,
        1.0,
        &matmul(k, (d, d), true, &t_k, (d, m), false),
    );
    let asymmetry =
        invariant_domain_adjoint(&inputs.paos, domain, &t_bar, &bar.fock, &mut out.paos)?;
    if asymmetry > ASYMMETRY || asymmetry.is_nan() {
        return Err(Error::numerical(format!(
            "dropped pair ({i}, {j}): its domain's rotation has a relative antisymmetric part of \
             {asymmetry:e}, above {ASYMMETRY:e}"
        )));
    }
    out.asymmetry = out.asymmetry.max(asymmetry);

    exchange_block_adjoint(
        pair,
        slabs,
        &domain.paos,
        frozen.domains.pair_aux.row(p),
        &inputs.metric,
        &matmul(&t_k, (d, m), false, t, (d, m), true),
        &mut out.fit,
    )
}
