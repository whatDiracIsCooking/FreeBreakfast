//! The pair stage backwards (#5762): [`pairs_adjoint`] reverses
//! [`crate::frozen::pair_stage`] at its converged amplitudes, from the
//! frozen energy `E_iterated + ΔE_PNO` to the stage's inputs, the slabs
//! `(i μ̃|K)`, the redundant `S̃` and `F̃`, `F_ij` and the packed metric.
//!
//! It chains the pieces' adjoints and adds the two maps none of them has:
//! the partners' overlaps `S^{ij,kl} = Q^ijᵀ S̃ Q^kl`, and the carries
//! `Q = T_D d` and `T_Dᵀ K T_D`. `notes/pairs.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::local_fit::Slab;
use fb_dlpno_mp2::pno::{amplitudes, pair_density};
use rayon::prelude::*;

use crate::frozen::{Frozen, PairInputs, PairStage, PairState};
use crate::local_fit::{FitAdjoint, exchange_block_adjoint};
use crate::pao::{PaosAdjoint, invariant_domain_adjoint};
use crate::pno::{self, Input, InputAdjoint, PnoAdjoint};
use crate::residual::{Partials, partials};

/// The largest antisymmetric part a pair may leave, relative: of `dᵀ d̄`
/// over the kept PNOs, and of its domain's rotation. Zero at converged
/// amplitudes; the residual's tolerance leaves some.
pub const ASYMMETRY: f64 = 1e-8;

/// Whether the PNO space answers a change of its pair density.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PnoResponse {
    /// The derivative of the frozen energy.
    #[default]
    Relaxed,
    /// The kept-dropped rotation left out: every pair's PNOs fixed
    /// combinations of its PAOs. It is no energy's derivative unless
    /// nothing is dropped.
    Unrelaxed,
}

/// The adjoints of [`PairInputs`], and what each pair's step met.
#[derive(Clone, Debug)]
pub struct PairsAdjoint {
    /// The slabs', and the metric's packed triangle (an off-diagonal
    /// element the sum of both orders).
    pub fit: FitAdjoint,
    /// `S̄̃` and `F̄̃`, symmetric. `coefficients` is zero: the pair stage
    /// does not read `P̃`, the transformation's adjoint fills it.
    pub paos: PaosAdjoint,
    /// `F̄_ij`, `n × n`, symmetric.
    pub fock: Vec<f64>,
    /// One per pair, in the order of `Frozen::domains.pairs`.
    pub diagnostics: Vec<PairDiagnostics>,
}

/// One pair's numbers for the close-out and the tests.
#[derive(Clone, Copy, Debug)]
pub struct PairDiagnostics {
    /// `n_a − n_x`, the smallest kept occupation less the largest dropped;
    /// infinite when nothing is dropped, or nothing kept.
    pub occupation_gap: f64,
    /// The Frobenius norm of what the PNO response adds to `K̄` in the
    /// domain's PAOs; zero when it is off.
    pub response: f64,
    /// The largest element of the antisymmetric part of `dᵀ d̄` over
    /// `d̄`'s largest, at most [`ASYMMETRY`].
    pub kept_asymmetry: f64,
    /// What `pao::invariant_domain_adjoint` returned: at most [`ASYMMETRY`]
    /// with the response on. With it off nothing holds it, since PNOs fixed
    /// in the PAOs do not turn with them.
    pub domain_asymmetry: f64,
}

/// The adjoint of the frozen energy with respect to `inputs`, `stage`
/// being `pair_stage(frozen, inputs, …)`.
///
/// It relies on the amplitudes being converged: `stage`'s residual is an
/// error of the result, to first order.
///
/// # Errors
///
/// `Error::numerical`, naming the pair or the domain: an occupation or an
/// overlap eigenvalue degenerate across its frozen cut, an antisymmetric
/// part above [`ASYMMETRY`] (the amplitudes are not converged enough), or an eigendecomposition not converging.
#[debug_requires(eq!(stage.pairs.len(), frozen.pairs.len()), "stage is frozen's")]
#[debug_requires(eq!(inputs.slabs.len(), frozen.n_lmo()), "one slab per LMO")]
pub fn pairs_adjoint(
    frozen: &Frozen,
    inputs: &PairInputs,
    stage: &PairStage,
    response: PnoResponse,
) -> Result<PairsAdjoint> {
    let nao = frozen.nao();
    let slabs: Vec<Slab<'_>> = inputs
        .slabs
        .iter()
        .map(|s| Slab {
            values: &s.values,
            paos: &s.paos,
            aux: &s.aux,
        })
        .collect();
    let hylleraas = partials(&stage.equations, &stage.solution.amplitudes);
    let couplings = couplings(stage);
    let pass = Pass {
        frozen,
        inputs,
        stage,
        slabs,
        hylleraas,
        couplings,
        response,
    };
    // One accumulator per thread, each over every `tasks`-th pair: the sums
    // are the same to the bit from run to run on as many threads.
    let tasks = rayon::current_num_threads().clamp(1, stage.pairs.len().max(1));
    let parts: Vec<PairsAdjoint> = (0..tasks)
        .into_par_iter()
        .map(|first| {
            let mut out = PairsAdjoint {
                fit: FitAdjoint::zeros(&pass.slabs, inputs.metric.len()),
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
    add(&mut total.fock, 1.0, &pass.hylleraas.fock);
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
    slabs: Vec<Slab<'a>>,
    hylleraas: Partials,
    couplings: Vec<Vec<Coupling>>,
    response: PnoResponse,
}

impl Pass<'_> {
    /// Pair `p`'s share of every adjoint, into `out`.
    fn pair(&self, p: usize, out: &mut PairsAdjoint) -> Result<PairDiagnostics> {
        let pair @ [i, j] = self.frozen.domains.pairs[p];
        let state = &self.stage.pairs[p];
        let (domain, pnos) = (&state.domain, &state.pno.pnos);
        let (d, m, n) = (domain.paos.len(), domain.len(), pnos.len());
        let t = &domain.transform;
        let n_lmo = self.frozen.n_lmo();
        let input = Input {
            pair,
            exchange: &state.exchange,
            energies: &domain.energies,
            f_ii: self.inputs.fock[i + i * n_lmo],
            f_jj: self.inputs.fock[j + j * n_lmo],
        };
        let own = &self.hylleraas.pairs[p];

        // Back to the PNOs: Q̄ through Q = T_D d, dᵀ K d, ΔE_PNO.
        let q_bar = self.overlaps(p, state, &mut out.paos.overlap);
        let mut bar = InputAdjoint::zeros(m);
        let mut pno_bar = PnoAdjoint {
            transform: matmul(t, (d, m), true, &q_bar, (d, n), false),
            fock: own.virtual_fock.clone(),
        };
        pno::exchange(&input, pnos, &own.exchange, &mut bar, &mut pno_bar);
        pno::correction(&input, pnos, &mut bar, &mut pno_bar);
        pno::absorb_fock(input.energies, pnos, &mut pno_bar, &mut bar.fock);
        let kept_asymmetry = kept_asymmetry(&pnos.transform, &pno_bar.transform, m, n);
        self.symmetric(pair, "dᵀ d̄ over the kept PNOs", kept_asymmetry)?;

        // The PNOs to the pair density, and that to K, φ and F.
        let mut answer = InputAdjoint::zeros(m);
        if self.response == PnoResponse::Relaxed && n < m {
            let amplitudes = amplitudes(input.exchange, input.energies, input.f_ii, input.f_jj);
            let density = pair_density(&amplitudes, m, i == j);
            let density_bar = pno::subspace(pair, &density, pnos, &pno_bar.transform)?;
            pno::density(&input, &density_bar, &mut answer);
            add(&mut bar.exchange, 1.0, &answer.exchange);
            add(&mut bar.fock, 1.0, &answer.fock);
        }
        out.fock[i + i * n_lmo] += bar.f_ii + answer.f_ii;
        out.fock[j + j * n_lmo] += bar.f_jj + answer.f_jj;

        // The domain's T_D: Q = T_D d, and k = T_Dᵀ K T_D.
        let k = &state.fitted;
        let t_k = matmul(t, (d, m), false, &bar.exchange, (m, m), false);
        let t_kt = matmul(t, (d, m), false, &bar.exchange, (m, m), true);
        let mut t_bar = matmul(&q_bar, (d, n), false, &pnos.transform, (m, n), true);
        add(
            &mut t_bar,
            1.0,
            &matmul(k, (d, d), false, &t_kt, (d, m), false),
        );
        add(
            &mut t_bar,
            1.0,
            &matmul(k, (d, d), true, &t_k, (d, m), false),
        );
        let domain_asymmetry =
            invariant_domain_adjoint(&self.inputs.paos, domain, &t_bar, &bar.fock, &mut out.paos)?;
        if self.response == PnoResponse::Relaxed {
            self.symmetric(pair, "the domain's rotation", domain_asymmetry)?;
        }

        // The local fit.
        let k_bar = matmul(&t_k, (d, m), false, t, (d, m), true);
        exchange_block_adjoint(
            pair,
            &self.slabs,
            &domain.paos,
            self.frozen.domains.pair_aux.row(p),
            &self.inputs.metric,
            &k_bar,
            &mut out.fit,
        )?;
        Ok(PairDiagnostics {
            occupation_gap: match (pnos.occupations.last(), pnos.dropped.first()) {
                (Some(kept), Some(dropped)) => kept - dropped,
                _ => f64::INFINITY,
            },
            response: answer.exchange.iter().map(|x| x * x).sum::<f64>().sqrt(),
            kept_asymmetry,
            domain_asymmetry,
        })
    }

    /// An error unless `asymmetry`, that of `what`, is at most
    /// [`ASYMMETRY`].
    fn symmetric(&self, [i, j]: [usize; 2], what: &str, asymmetry: f64) -> Result<()> {
        if asymmetry <= ASYMMETRY {
            return Ok(());
        }
        Err(Error::numerical(format!(
            "pair ({i}, {j}): {what} has a relative antisymmetric part of {asymmetry:e}, above \
             {ASYMMETRY:e}, with a largest residual element of {:e}: the amplitudes are not \
             converged",
            self.stage.solution.residual
        )))
    }

    /// `Q̄` of pair `p`, `d × n`, from every overlap `S^{ij,kl} = Q^ijᵀ S̃
    /// Q^kl` its `Q` enters, and its half of their `S̄̃`.
    ///
    /// An overlap is linear in both its Qs, so with
    /// `Y = Σ_q Q^q (S̄^{pq}ᵀ + S̄^{qp})` over the redundant PAOs,
    /// `Q̄^p = S̃ Y`, and `½ Σ_p Q^p Yᵀ` is `Σ sym(Q^p S̄^{pq} Q^qᵀ)`.
    fn overlaps(&self, p: usize, state: &PairState, overlap_bar: &mut [f64]) -> Vec<f64> {
        let nao = self.inputs.paos.nao;
        let (d, n) = (state.domain.paos.len(), state.pno.pnos.len());
        let mut y = vec![0.0; nao * n];
        for coupling in &self.couplings[p] {
            let other = &self.stage.pairs[coupling.other];
            let (d_q, n_q) = (other.domain.paos.len(), other.pno.pnos.len());
            let of = &self.hylleraas.pairs[coupling.owner];
            let s_bar = of
                .kj
                .get(coupling.at)
                .unwrap_or_else(|| &of.ik[coupling.at - of.kj.len()]);
            let (dims, transpose) = if coupling.owner == p {
                ((n, n_q), true)
            } else {
                ((n_q, n), false)
            };
            let part = matmul(&other.q, (d_q, n_q), false, s_bar, dims, transpose);
            for a in 0..n {
                for (r, &mu) in other.domain.paos.iter().enumerate() {
                    y[mu + a * nao] += part[r + a * d_q];
                }
            }
        }
        // S̃ is symmetric: its columns over the domain are the rows wanted.
        let mut columns = Vec::with_capacity(nao * d);
        for &mu in &state.domain.paos {
            columns.extend_from_slice(&self.inputs.paos.overlap[mu * nao..(mu + 1) * nao]);
        }
        let half = matmul(&y, (nao, n), false, &state.q, (d, n), true);
        for (r, &mu) in state.domain.paos.iter().enumerate() {
            add(
                &mut overlap_bar[mu * nao..(mu + 1) * nao],
                0.5,
                &half[r * nao..(r + 1) * nao],
            );
        }
        matmul(&columns, (nao, d), true, &y, (nao, n), false)
    }
}

/// The largest element of `(dᵀ d̄ − d̄ᵀ d) / 2` over `d̄`'s largest, each
/// `m × n`; zero for a zero `d̄`.
fn kept_asymmetry(transform: &[f64], transform_bar: &[f64], m: usize, n: usize) -> f64 {
    let scale = transform_bar.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
    let inside = matmul(transform, (m, n), true, transform_bar, (m, n), false);
    let mut largest = 0.0_f64;
    for b in 0..n {
        for a in 0..b {
            let half = 0.5 * (inside[a + b * n] - inside[b + a * n]).abs();
            largest = if half.is_nan() {
                half
            } else {
                largest.max(half)
            };
        }
    }
    if scale > 0.0 {
        largest / scale
    } else {
        largest
    }
}

/// `y += factor x`.
fn add(y: &mut [f64], factor: f64, x: &[f64]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += factor * x);
}
