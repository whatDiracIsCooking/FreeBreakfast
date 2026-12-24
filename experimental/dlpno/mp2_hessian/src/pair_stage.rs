//! The pair stage to first order (#6112; `../README.md`, "The Hessian",
//! "The forward tangents"): the derivative along v of
//! `fb_dlpno_mp2_gradient::frozen::pair_stage`, from its four inputs'
//! tangents to the energy's.
//!
//! - [`PairInputsTangent`]: `PairInputs` along v; the orbital stage's
//!   tangent fills it.
//! - [`pair_stage_tangent`]: one rayon task a pair for the domain, the local
//!   fit, the carry `(T_Dᵀ K T_D)^v`, the PNOs and `Q^v`; then the partners'
//!   overlaps, the first-order amplitudes and dE.
//! - [`PairStageTangent`]: all of it, which is what the stage's adjoint's
//!   tangent reads.
//!
//! `notes/pair_stage.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::local_fit::Slab;
use fb_dlpno_mp2::residual::{Partner, Solver};
use fb_dlpno_mp2_gradient::frozen::{Frozen, PairInputs, PairStage, PairState};
use fb_dlpno_mp2_gradient::gradient::RESIDUAL_TOLERANCE;
use fb_dlpno_mp2_gradient::pno::Input;
use fb_dlpno_mp2_gradient::residual::partials;
use rayon::prelude::*;

use crate::amplitudes::{
    AmplitudesSolution, EquationsTangent, PairTangent, energy_tangent, solve_tangent,
};
use crate::domain::{DomainTangent, domain_tangent};
use crate::local_fit::PairFit;
use crate::pno::{
    AmplitudesTangent, PnoInputTangent, PnosTangent, add, amplitudes_tangent, correction_tangent,
    pnos_tangent,
};

/// [`PairInputs`] along v, each field in the layout of what it is the
/// derivative of.
#[derive(Clone, Debug)]
pub struct PairInputsTangent {
    /// `(i μ̃|K)^v`: per LMO, over its slab's own lists.
    pub slabs: Vec<Vec<f64>>,
    /// `S̃^v` of `Paos::overlap`, `nao × nao`, symmetric. (The pair stage
    /// does not read `P̃`.)
    pub pao_overlap: Vec<f64>,
    /// `F̃^v` of `Paos::fock`, `nao × nao`, symmetric.
    pub pao_fock: Vec<f64>,
    /// `F_ij^v`, `n × n`, symmetric.
    pub fock: Vec<f64>,
    /// `V^v`, the packed triangle's elements differentiated.
    pub metric: Vec<f64>,
}

impl PairInputsTangent {
    /// Every field has the length of `inputs`'.
    #[must_use]
    pub fn matches(&self, inputs: &PairInputs) -> bool {
        self.slabs.len() == inputs.slabs.len()
            && self
                .slabs
                .iter()
                .zip(&inputs.slabs)
                .all(|(v, slab)| v.len() == slab.values.len())
            && self.pao_overlap.len() == inputs.paos.overlap.len()
            && self.pao_fock.len() == inputs.paos.fock.len()
            && self.fock.len() == inputs.fock.len()
            && self.metric.len() == inputs.metric.len()
    }

    /// `[S̃^v, F̃^v]`, as the domain's functions take them.
    #[must_use]
    pub fn paos(&self) -> [&[f64]; 2] {
        [&self.pao_overlap, &self.pao_fock]
    }
}

/// One pair's [`PairState`] along v, in the frames `../README.md`, "The
/// frames", has: none is the derivative of the state's own basis vectors.
#[derive(Clone, Debug)]
pub struct PairStateTangent {
    /// `T_D^v`, `φ^v` and the domain's cut.
    pub domain: DomainTangent,
    /// The local fit's factor and solved sides, independent of v.
    pub fit: PairFit,
    /// `K^v` in the redundant PAOs, `d × d`.
    pub fitted: Vec<f64>,
    /// The PNO stage's input along v: `k^v = (T_Dᵀ K T_D)^v`, `φ^v`,
    /// `F_ii^v` and `F_jj^v`.
    pub input: PnoInputTangent,
    /// The semicanonical amplitudes and the pair density, with `t^v` and
    /// `D^v`.
    pub amplitudes: AmplitudesTangent,
    /// `d^v`, `f^v`, `(dᵀ k d)^v` and the pair density's cut.
    pub pnos: PnosTangent,
    /// `Q^v = T_D^v d + T_D d^v`, `d × pnos.len()`.
    pub q: Vec<f64>,
}

/// [`PairStage`] along v; every list in the order of
/// `Frozen::domains.pairs`.
#[derive(Clone, Debug)]
pub struct PairStageTangent {
    /// Each pair's.
    pub pairs: Vec<PairStateTangent>,
    /// The residual equations' inputs along v.
    pub equations: EquationsTangent,
    /// `T^v`.
    pub solution: AmplitudesSolution,
    /// `E_iterated^v`, hartree/bohr.
    pub iterated: f64,
    /// `ΔE_PNO^v`, hartree/bohr.
    pub delta_e_pno: f64,
}

impl PairStageTangent {
    /// The frozen energy's derivative.
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.iterated + self.delta_e_pno
    }
}

/// The PNO stage's input of pair `p`, `state` being the stage's.
pub(crate) fn input_of<'a>(
    frozen: &Frozen,
    inputs: &PairInputs,
    state: &'a PairState,
    p: usize,
) -> Input<'a> {
    let pair @ [i, j] = frozen.domains.pairs[p];
    let n = frozen.n_lmo();
    Input {
        pair,
        exchange: &state.exchange,
        energies: &state.domain.energies,
        f_ii: inputs.fock[i + i * n],
        f_jj: inputs.fock[j + j * n],
    }
}

/// The derivative of `pair_stage(frozen, inputs, …)`, `stage`, along
/// `inputs_v`, the first-order residual to [`RESIDUAL_TOLERANCE`].
///
/// It relies on the amplitudes being converged: `stage`'s residual is an
/// error of `T^v` and of the energy's derivative, to first order.
///
/// # Errors
///
/// `Error::numerical`, naming the pair or the domain's atoms: an occupation
/// or an overlap eigenvalue degenerate across its frozen cut, a local metric
/// block that is not positive definite, or an eigendecomposition or the
/// first-order residual not converging.
#[debug_requires(eq!(stage.pairs.len(), frozen.pairs.len()), "stage is frozen's")]
#[debug_requires(eq!(inputs.slabs.len(), frozen.n_lmo()), "one slab per LMO")]
#[debug_requires(inputs_v.matches(inputs), "inputs_v is laid out as inputs")]
pub fn pair_stage_tangent(
    frozen: &Frozen,
    inputs: &PairInputs,
    stage: &PairStage,
    inputs_v: &PairInputsTangent,
) -> Result<PairStageTangent> {
    let slabs: Vec<Slab<'_>> = inputs
        .slabs
        .iter()
        .map(|s| Slab {
            values: &s.values,
            paos: &s.paos,
            aux: &s.aux,
        })
        .collect();
    let (pairs, corrections): (Vec<PairStateTangent>, Vec<f64>) = (0..stage.pairs.len())
        .into_par_iter()
        .map(|p| pair_state_tangent(frozen, inputs, &slabs, &stage.pairs[p], inputs_v, p))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .unzip();
    let equations = EquationsTangent {
        fock: inputs_v.fock.clone(),
        pairs: (0..pairs.len())
            .into_par_iter()
            .map(|p| coupled_tangent(inputs, inputs_v, stage, &pairs, p))
            .collect(),
    };
    let t = &stage.solution.amplitudes;
    let solver = Solver {
        tolerance: RESIDUAL_TOLERANCE,
        ..Solver::default()
    };
    let solution = solve_tangent(&stage.equations, t, &equations, &solver)?;
    Ok(PairStageTangent {
        iterated: energy_tangent(&partials(&stage.equations, t), &equations),
        delta_e_pno: corrections.iter().sum(),
        pairs,
        equations,
        solution,
    })
}

/// Pair `p` up to `Q^v`, and its `ΔE_PNO^v`.
fn pair_state_tangent(
    frozen: &Frozen,
    inputs: &PairInputs,
    slabs: &[Slab<'_>],
    state: &PairState,
    inputs_v: &PairInputsTangent,
    p: usize,
) -> Result<(PairStateTangent, f64)> {
    let (domain, pnos) = (&state.domain, &state.pno.pnos);
    let (d, m, n) = (domain.paos.len(), domain.len(), pnos.len());
    let (dd, dm) = ((d, d), (d, m));
    let input = input_of(frozen, inputs, state, p);
    let domain_v = domain_tangent(&inputs.paos, domain, inputs_v.paos())?;
    let fit = PairFit::new(
        input.pair,
        slabs,
        &domain.paos,
        frozen.domains.pair_aux.row(p),
        &inputs.metric,
    )?;
    let fitted = fit.exchange_block_tangent(&inputs_v.slabs, &inputs_v.metric);

    // T_Dᵀ (K^v T_D + K T_D^v) + T_D^vᵀ K T_D.
    let (t, t_v) = (&domain.transform, &domain_v.transform);
    let mut right = matmul(&fitted, dd, false, t, dm, false);
    add(
        &mut right,
        1.0,
        &matmul(&state.fitted, dd, false, t_v, dm, false),
    );
    let mut exchange = matmul(t, dm, true, &right, dm, false);
    let k_t = matmul(&state.fitted, dd, false, t, dm, false);
    add(&mut exchange, 1.0, &matmul(t_v, dm, true, &k_t, dm, false));

    let (n_lmo, [i, j]) = (frozen.n_lmo(), input.pair);
    let input_v = PnoInputTangent {
        exchange,
        fock: domain_v.fock.clone(),
        f_ii: inputs_v.fock[i + i * n_lmo],
        f_jj: inputs_v.fock[j + j * n_lmo],
    };
    let amplitudes = amplitudes_tangent(&input, &input_v);
    let pnos_v = pnos_tangent(
        &input,
        &input_v,
        pnos,
        &amplitudes.density,
        &amplitudes.density_v,
    )?;
    let mut q = matmul(t_v, dm, false, &pnos.transform, (m, n), false);
    add(
        &mut q,
        1.0,
        &matmul(t, dm, false, &pnos_v.transform, (m, n), false),
    );
    let correction = correction_tangent(&input, &input_v, pnos, &pnos_v);
    let tangent = PairStateTangent {
        domain: domain_v,
        fit,
        fitted,
        input: input_v,
        amplitudes,
        pnos: pnos_v,
        q,
    };
    Ok((tangent, correction))
}

/// Pair `p`'s residual inputs along v, its partners' overlaps by
/// `S^v = Q^pᵀ (S̃^v Q^q + S̃ Q^{q,v}) + Q^{p,v}ᵀ S̃ Q^q`.
fn coupled_tangent(
    inputs: &PairInputs,
    inputs_v: &PairInputsTangent,
    stage: &PairStage,
    pairs_v: &[PairStateTangent],
    p: usize,
) -> PairTangent {
    let (a, a_v) = (&stage.pairs[p], &pairs_v[p]);
    let nao = inputs.paos.nao;
    let pm = (a.domain.paos.len(), a.pno.pnos.len());
    let along = |partner: &Partner| {
        let (b, b_v) = (&stage.pairs[partner.pair], &pairs_v[partner.pair]);
        let qm = (b.domain.paos.len(), b.pno.pnos.len());
        let pq = (pm.0, qm.0);
        let [s, s_v] = [&inputs.paos.overlap, &inputs_v.pao_overlap]
            .map(|full| between(full, nao, &a.domain.paos, &b.domain.paos));
        let mut right = matmul(&s_v, pq, false, &b.q, qm, false);
        add(&mut right, 1.0, &matmul(&s, pq, false, &b_v.q, qm, false));
        let mut out = matmul(&a.q, pm, true, &right, (pm.0, qm.1), false);
        let still = matmul(&s, pq, false, &b.q, qm, false);
        add(
            &mut out,
            1.0,
            &matmul(&a_v.q, pm, true, &still, (pm.0, qm.1), false),
        );
        out
    };
    let own = &stage.equations.pairs[p];
    PairTangent {
        exchange: a_v.pnos.exchange.clone(),
        virtual_fock: a_v.pnos.fock.clone(),
        kj: own.kj.iter().map(along).collect(),
        ik: own.ik.iter().map(along).collect(),
    }
}

/// The `rows × cols` block of the `n × n` matrix `full`.
fn between(full: &[f64], n: usize, rows: &[usize], cols: &[usize]) -> Vec<f64> {
    cols.iter()
        .flat_map(|&nu| rows.iter().map(move |&mu| full[mu + nu * n]))
        .collect()
}
