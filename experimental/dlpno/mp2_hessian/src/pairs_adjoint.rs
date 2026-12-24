//! The pair stage's adjoint to first order (#6115; `../README.md`, "The
//! Hessian", "The reverse tangents"): the derivative along v of
//! `fb_dlpno_mp2_gradient::pairs::pairs_adjoint`, its steps in its order,
//! each replaced by its module's tangent. With
//! [`crate::pair_stage`] it is the pair stage's Hessian-vector product.
//!
//! It adds the maps no module has: the partners' overlaps', and the carries
//! `Q = T_D d` and `k = T_Dᵀ K T_D`, each the product rule over the
//! gradient's. The PNO response is always on: with it off the gradient's
//! result is no energy's derivative, and has no Hessian.
//!
//! `notes/pairs_adjoint.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2_gradient::frozen::{Frozen, PairInputs, PairStage};
use fb_dlpno_mp2_gradient::local_fit::FitAdjoint;
use fb_dlpno_mp2_gradient::pao::PaosAdjoint;
use fb_dlpno_mp2_gradient::pno::{self, InputAdjoint, PnoAdjoint};
use fb_dlpno_mp2_gradient::residual::{Partials, partials};
use rayon::prelude::*;

use crate::domain_adjoint::invariant_domain_adjoint_tangent;
use crate::pair_stage::{PairInputsTangent, PairStageTangent, input_of};
use crate::partials::partials_tangent;
use crate::pno::add;
use crate::pno_adjoint::{
    absorb_fock_tangent, correction_tangent, density_tangent, exchange_tangent,
};
use crate::subspace::subspace_tangent;

/// The largest antisymmetric part a pair may leave, of `(dᵀ d̄)^v` over the
/// kept PNOs and of its domain's rotation, relative to the larger of the
/// tangent's own terms and the gradient's: along a translation the tangents
/// are rounding and only the gradient's have a size. Zero at converged
/// amplitudes; the two residuals' tolerances leave some.
pub const ASYMMETRY: f64 = 1e-6;

/// `PairsAdjoint` along v: `H v` over the pair stage's inputs.
#[derive(Clone, Debug)]
pub struct PairsAdjointTangent {
    /// The slabs', and the metric's packed triangle (an off-diagonal
    /// element the sum of both orders).
    pub fit: FitAdjoint,
    /// `S̄̃^v` and `F̄̃^v`, symmetric. `coefficients` is zero, as the
    /// gradient's is here.
    pub paos: PaosAdjoint,
    /// `F̄_ij^v`, `n × n`, symmetric.
    pub fock: Vec<f64>,
    /// One per pair, in the order of `Frozen::domains.pairs`.
    pub diagnostics: Vec<PairDiagnostics>,
}

/// One pair's numbers for the study and the tests.
#[derive(Clone, Copy, Debug)]
pub struct PairDiagnostics {
    /// `n_a − n_x`, the smallest kept occupation less the largest dropped;
    /// infinite when nothing is dropped, or nothing kept.
    pub occupation_gap: f64,
    /// The Frobenius norm of what `subspace`'s tangent adds to `K̄^v` in
    /// the domain's PAOs; zero when nothing is dropped.
    pub response: f64,
    /// The largest element of the antisymmetric part of `(dᵀ d̄)^v` over the
    /// largest of its two terms and of `dᵀ d̄`, at most [`ASYMMETRY`].
    pub kept_asymmetry: f64,
    /// What `invariant_domain_adjoint_tangent` returned, at most
    /// [`ASYMMETRY`].
    pub domain_asymmetry: f64,
}

/// The derivative along `inputs_v` of `pairs_adjoint(frozen, inputs,
/// stage, PnoResponse::Relaxed)`, `stage_v` being `pair_stage_tangent`'s of
/// the same arguments.
///
/// It relies on both sets of amplitudes being converged: their residuals
/// are errors of the result, to first order.
///
/// # Errors
///
/// `Error::numerical`, naming the pair, for an antisymmetric part above
/// [`ASYMMETRY`]: the amplitudes are not converged enough, or a cut's gap is
/// at rounding. (A degenerate cut is `pair_stage_tangent`'s error.)
#[debug_requires(eq!(stage.pairs.len(), frozen.pairs.len()), "stage is frozen's")]
#[debug_requires(eq!(stage_v.pairs.len(), frozen.pairs.len()), "stage_v is frozen's")]
#[debug_requires(inputs_v.matches(inputs), "inputs_v is laid out as inputs")]
pub fn pairs_adjoint_tangent(
    frozen: &Frozen,
    inputs: &PairInputs,
    stage: &PairStage,
    inputs_v: &PairInputsTangent,
    stage_v: &PairStageTangent,
) -> Result<PairsAdjointTangent> {
    tangent(frozen, inputs, stage, inputs_v, stage_v, true)
}

/// [`pairs_adjoint_tangent`] with what `subspace`'s tangent adds left out,
/// and so with neither symmetry check: no derivative of anything once a PNO
/// is dropped. It is what the tests show the check to see.
///
/// # Errors
///
/// None of its own.
#[doc(hidden)]
#[debug_requires(eq!(stage.pairs.len(), frozen.pairs.len()), "stage is frozen's")]
#[debug_requires(eq!(stage_v.pairs.len(), frozen.pairs.len()), "stage_v is frozen's")]
#[debug_requires(inputs_v.matches(inputs), "inputs_v is laid out as inputs")]
pub fn without_subspace(
    frozen: &Frozen,
    inputs: &PairInputs,
    stage: &PairStage,
    inputs_v: &PairInputsTangent,
    stage_v: &PairStageTangent,
) -> Result<PairsAdjointTangent> {
    tangent(frozen, inputs, stage, inputs_v, stage_v, false)
}

fn tangent(
    frozen: &Frozen,
    inputs: &PairInputs,
    stage: &PairStage,
    inputs_v: &PairInputsTangent,
    stage_v: &PairStageTangent,
    subspace: bool,
) -> Result<PairsAdjointTangent> {
    let (t, t_v) = (&stage.solution.amplitudes, &stage_v.solution.amplitudes);
    let pass = Pass {
        frozen,
        inputs,
        stage,
        inputs_v,
        stage_v,
        hylleraas: partials(&stage.equations, t),
        hylleraas_v: partials_tangent(&stage.equations, [t, t_v], &stage_v.equations),
        couplings: couplings(stage),
        subspace,
    };
    // One accumulator per thread, each over every `tasks`-th pair: the sums
    // are the same to the bit from run to run on as many threads.
    let nao = frozen.nao();
    let tasks = rayon::current_num_threads().clamp(1, stage.pairs.len().max(1));
    let parts: Vec<PairsAdjointTangent> = (0..tasks)
        .into_par_iter()
        .map(|first| {
            let mut out = PairsAdjointTangent {
                fit: FitAdjoint {
                    slabs: inputs
                        .slabs
                        .iter()
                        .map(|s| vec![0.0; s.values.len()])
                        .collect(),
                    metric: vec![0.0; inputs.metric.len()],
                },
                paos: PaosAdjoint::zeros(nao),
                fock: vec![0.0; inputs.fock.len()],
                diagnostics: Vec::new(),
            };
            for p in (first..stage.pairs.len()).step_by(tasks) {
                let diagnostics = pass.pair(p, &mut out)?;
                out.diagnostics.push(diagnostics);
            }
            Ok(out)
        })
        .collect::<Result<_>>()?;

    let diagnostics = (0..stage.pairs.len())
        .map(|p| parts[p % tasks].diagnostics[p / tasks])
        .collect();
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
    }
    add(&mut total.fock, 1.0, &pass.hylleraas_v.fock);
    total.diagnostics = diagnostics;
    Ok(total)
}

/// One stored overlap that a pair's `Q` enters.
struct Coupling {
    /// The pair at its other end.
    other: usize,
    /// The pair whose equation stores it, and its place in the list of that
    /// pair's `kj` partners and then its `ik` ones.
    owner: usize,
    at: usize,
}

/// Per pair, every overlap its `Q` enters: its own partners', and those of
/// the pairs it is a partner of.
fn couplings(stage: &PairStage) -> Vec<Vec<Coupling>> {
    let mut of: Vec<Vec<Coupling>> = stage.pairs.iter().map(|_| Vec::new()).collect();
    for (owner, pair) in stage.equations.pairs.iter().enumerate() {
        for (at, partner) in pair.kj.iter().chain(&pair.ik).enumerate() {
            for (p, other) in [(owner, partner.pair), (partner.pair, owner)] {
                of[p].push(Coupling { other, owner, at });
            }
        }
    }
    of
}

/// What every pair's step reads.
struct Pass<'a> {
    frozen: &'a Frozen,
    inputs: &'a PairInputs,
    stage: &'a PairStage,
    inputs_v: &'a PairInputsTangent,
    stage_v: &'a PairStageTangent,
    hylleraas: Partials,
    hylleraas_v: Partials,
    couplings: Vec<Vec<Coupling>>,
    subspace: bool,
}

impl Pass<'_> {
    /// Pair `p`'s share of every adjoint's derivative, into `out`.
    fn pair(&self, p: usize, out: &mut PairsAdjointTangent) -> Result<PairDiagnostics> {
        let (state, state_v) = (&self.stage.pairs[p], &self.stage_v.pairs[p]);
        let (domain, pnos) = (&state.domain, &state.pno.pnos);
        let (domain_v, pnos_v) = (&state_v.domain, &state_v.pnos);
        let (d, m, n) = (domain.paos.len(), domain.len(), pnos.len());
        let (dm, dn, mn) = ((d, m), (d, n), (m, n));
        let (t, t_v) = (&domain.transform, &domain_v.transform);
        let input = input_of(self.frozen, self.inputs, state, p);
        let input_v = &state_v.input;
        let pair @ [i, j] = input.pair;
        let (own, own_v) = (&self.hylleraas.pairs[p], &self.hylleraas_v.pairs[p]);

        // Back to the PNOs: Q̄ through Q = T_D d, dᵀ K d, ΔE_PNO; each step
        // the gradient's and then its tangent.
        let [q_bar, q_bar_v] = self.overlaps(p, &mut out.paos.overlap);
        let (mut bar, mut bar_v) = (InputAdjoint::zeros(m), InputAdjoint::zeros(m));
        let mut pno_bar = PnoAdjoint {
            transform: matmul(t, dm, true, &q_bar, dn, false),
            fock: own.virtual_fock.clone(),
        };
        let mut pno_bar_v = PnoAdjoint {
            transform: product_tangent([t, t_v], dm, true, [&q_bar, &q_bar_v], dn, false),
            fock: own_v.virtual_fock.clone(),
        };
        pno::exchange(&input, pnos, &own.exchange, &mut bar, &mut pno_bar);
        exchange_tangent(
            &input,
            input_v,
            pnos,
            pnos_v,
            [&own.exchange, &own_v.exchange],
            &mut bar_v,
            &mut pno_bar_v,
        );
        pno::correction(&input, pnos, &mut bar, &mut pno_bar);
        correction_tangent(
            &input,
            input_v,
            &state_v.amplitudes,
            pnos,
            pnos_v,
            &mut bar_v,
            &mut pno_bar_v,
        );
        let f_bar = pno_bar.fock.clone();
        pno::absorb_fock(input.energies, pnos, &mut pno_bar, &mut bar.fock);
        absorb_fock_tangent(
            &input,
            input_v,
            pnos,
            pnos_v,
            &f_bar,
            &mut pno_bar_v,
            &mut bar_v.fock,
        );
        let (d_bar, d_bar_v) = (&pno_bar.transform, &pno_bar_v.transform);
        let kept_asymmetry =
            kept_asymmetry([&pnos.transform, &pnos_v.transform], [d_bar, d_bar_v], mn);
        self.symmetric(pair, "(dᵀ d̄)^v over the kept PNOs", kept_asymmetry)?;

        // The PNOs to the pair density, and that to K, φ and F.
        let density_v = &state_v.amplitudes.density_v;
        let space = subspace_tangent(pnos, pnos_v.cut.as_ref(), density_v, d_bar, d_bar_v);
        let mut answer_v = InputAdjoint::zeros(m);
        if pnos_v.cut.is_some() {
            pno::density(&input, &space.density, &mut bar);
            if self.subspace {
                density_tangent(
                    &input,
                    input_v,
                    &state_v.amplitudes,
                    &space.density,
                    &space.density_v,
                    &mut answer_v,
                );
            }
        }
        add(&mut bar_v.exchange, 1.0, &answer_v.exchange);
        add(&mut bar_v.fock, 1.0, &answer_v.fock);
        let n_lmo = self.frozen.n_lmo();
        out.fock[i + i * n_lmo] += bar_v.f_ii + answer_v.f_ii;
        out.fock[j + j * n_lmo] += bar_v.f_jj + answer_v.f_jj;

        // The domain's T_D: Q = T_D d, and k = T_Dᵀ K T_D, whose adjoint is
        // K T_D k̄ᵀ + Kᵀ T_D k̄.
        let k_bars = [&bar.exchange[..], &bar_v.exchange];
        let mut t_bar = matmul(&q_bar, dn, false, &pnos.transform, mn, true);
        let mut t_bar_v = product_tangent(
            [&q_bar, &q_bar_v],
            dn,
            false,
            [&pnos.transform, &pnos_v.transform],
            mn,
            true,
        );
        let fitted = [&state.fitted[..], &state_v.fitted];
        let (dd, mm) = ((d, d), (m, m));
        for transpose in [false, true] {
            let half = matmul(t, dm, false, k_bars[0], mm, !transpose);
            let half_v = product_tangent([t, t_v], dm, false, k_bars, mm, !transpose);
            add(
                &mut t_bar,
                1.0,
                &matmul(fitted[0], dd, transpose, &half, dm, false),
            );
            let term = product_tangent(fitted, dd, transpose, [&half, &half_v], dm, false);
            add(&mut t_bar_v, 1.0, &term);
        }
        let domain_asymmetry = invariant_domain_adjoint_tangent(
            &self.inputs.paos,
            self.inputs_v.paos(),
            domain,
            domain_v,
            [&t_bar, &t_bar_v],
            [&bar.fock, &bar_v.fock],
            &mut out.paos,
        );
        self.symmetric(pair, "the domain's rotation", domain_asymmetry)?;

        // The local fit, K̄ = T_D k̄ T_Dᵀ.
        let half = matmul(t, dm, false, k_bars[0], mm, false);
        let half_v = product_tangent([t, t_v], dm, false, k_bars, mm, false);
        let k_bar = matmul(&half, dm, false, t, dm, true);
        let k_bar_v = product_tangent([&half, &half_v], dm, false, [t, t_v], dm, true);
        state_v.fit.exchange_block_adjoint_tangent(
            &self.inputs_v.slabs,
            &self.inputs_v.metric,
            [&k_bar, &k_bar_v],
            &mut out.fit,
        );
        Ok(PairDiagnostics {
            occupation_gap: space.gap,
            response: answer_v.exchange.iter().map(|x| x * x).sum::<f64>().sqrt(),
            kept_asymmetry,
            domain_asymmetry,
        })
    }

    /// An error unless `asymmetry`, that of `what`, is at most
    /// [`ASYMMETRY`]; nothing holds it with `subspace`'s tangent left out.
    fn symmetric(&self, [i, j]: [usize; 2], what: &str, asymmetry: f64) -> Result<()> {
        if asymmetry <= ASYMMETRY || !self.subspace {
            return Ok(());
        }
        Err(Error::numerical(format!(
            "pair ({i}, {j}): {what} has a relative antisymmetric part of {asymmetry:e}, above \
             {ASYMMETRY:e}, with a largest residual element of {:e} and a first-order one of \
             {:e}: the amplitudes are not converged",
            self.stage.solution.residual, self.stage_v.solution.residual
        )))
    }

    /// `[Q̄, Q̄^v]` of pair `p`, `d × n`, and its half of the overlaps'
    /// `S̄̃^v`. The gradient's `Y = Σ_q Q^q (S̄^{pq}ᵀ + S̄^{qp})` over the
    /// redundant PAOs, `Q̄^p = S̃ Y` and `½ Σ_p Q^p Yᵀ`, by the product rule.
    fn overlaps(&self, p: usize, overlap_bar_v: &mut [f64]) -> [Vec<f64>; 2] {
        let nao = self.inputs.paos.nao;
        let state = &self.stage.pairs[p];
        let (d, n) = (state.domain.paos.len(), state.pno.pnos.len());
        let (mut y, mut y_v) = (vec![0.0; nao * n], vec![0.0; nao * n]);
        for coupling in &self.couplings[p] {
            let other = &self.stage.pairs[coupling.other];
            let other_q_v = &self.stage_v.pairs[coupling.other].q;
            let (d_q, n_q) = (other.domain.paos.len(), other.pno.pnos.len());
            let [s_bar, s_bar_v] = [&self.hylleraas, &self.hylleraas_v].map(|partials| {
                let of = &partials.pairs[coupling.owner];
                of.kj
                    .get(coupling.at)
                    .unwrap_or_else(|| &of.ik[coupling.at - of.kj.len()])
            });
            let (dims, transpose) = if coupling.owner == p {
                ((n, n_q), true)
            } else {
                ((n_q, n), false)
            };
            let part = matmul(&other.q, (d_q, n_q), false, s_bar, dims, transpose);
            let part_v = product_tangent(
                [&other.q, other_q_v],
                (d_q, n_q),
                false,
                [s_bar, s_bar_v],
                dims,
                transpose,
            );
            for a in 0..n {
                for (r, &mu) in other.domain.paos.iter().enumerate() {
                    y[mu + a * nao] += part[r + a * d_q];
                    y_v[mu + a * nao] += part_v[r + a * d_q];
                }
            }
        }
        let half_v = product_tangent(
            [&y, &y_v],
            (nao, n),
            false,
            [&state.q, &self.stage_v.pairs[p].q],
            (d, n),
            true,
        );
        for (r, &mu) in state.domain.paos.iter().enumerate() {
            add(
                &mut overlap_bar_v[mu * nao..(mu + 1) * nao],
                0.5,
                &half_v[r * nao..(r + 1) * nao],
            );
        }
        // S̃ is symmetric: its columns over the domain are the rows wanted.
        let columns = |full: &[f64]| -> Vec<f64> {
            let column = |&mu: &usize| full[mu * nao..(mu + 1) * nao].iter().copied();
            state.domain.paos.iter().flat_map(column).collect()
        };
        let s = columns(&self.inputs.paos.overlap);
        let s_v = columns(&self.inputs_v.pao_overlap);
        [
            matmul(&s, (nao, d), true, &y, (nao, n), false),
            product_tangent([&s, &s_v], (nao, d), true, [&y, &y_v], (nao, n), false),
        ]
    }
}

/// `(op(A) op(B))^v` of `[A, A^v]` and `[B, B^v]`, the rest `matmul`'s.
fn product_tangent(
    [a, a_v]: [&[f64]; 2],
    a_dims: (usize, usize),
    transpose_a: bool,
    [b, b_v]: [&[f64]; 2],
    b_dims: (usize, usize),
    transpose_b: bool,
) -> Vec<f64> {
    let mut out = matmul(a_v, a_dims, transpose_a, b, b_dims, transpose_b);
    add(
        &mut out,
        1.0,
        &matmul(a, a_dims, transpose_a, b_v, b_dims, transpose_b),
    );
    out
}

/// The largest element of the antisymmetric part of `(dᵀ d̄)^v`, d `m × n`,
/// over the largest of its two terms and of `dᵀ d̄`, NaN for one; zero for
/// all of them zero.
fn kept_asymmetry([d, d_v]: [&[f64]; 2], [bar, bar_v]: [&[f64]; 2], dims: (usize, usize)) -> f64 {
    let n = dims.1;
    let [first, second, still] =
        [(d_v, bar), (d, bar_v), (d, bar)].map(|(d, bar)| matmul(d, dims, true, bar, dims, false));
    let scale = [&first, &second, &still]
        .into_iter()
        .flatten()
        .fold(0.0_f64, |s, x| s.max(x.abs()));
    let total: Vec<f64> = first.iter().zip(&second).map(|(a, b)| a + b).collect();
    let apart = (0..n * n)
        .map(|x| 0.5 * (total[x] - total[x / n + x % n * n]).abs())
        .fold(0.0_f64, |s, x| if s.is_nan() || x <= s { s } else { x });
    if scale > 0.0 { apart / scale } else { apart }
}
