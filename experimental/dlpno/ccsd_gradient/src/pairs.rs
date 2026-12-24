//! The pair stage backwards (#6225): [`pairs_adjoint`] reverses
//! [`crate::frozen::pair_stage`] at its converged amplitudes and multipliers,
//! from the frozen energy `E_CCSD + E_weak + ΔE_PNO` to the stage's inputs:
//! the three integral sets, the redundant `S̃` and `F̃`, `F_ij` and the packed
//! metric.
//!
//! It has no equation of its own: `residual`'s adjoint at λ with `energy`'s
//! partials beside it, `blocks` and `spaces` from there to every space's `Q̄`,
//! then `pno`'s chain a pair and `../mp2_gradient`'s domain and exchange
//! block. `notes/pairs.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::linalg::add;
use fb_dlpno_ccsd::pno_integrals::Source;
use fb_dlpno_ccsd::transform_vv::{LikePairs, PairIntegrals};
use fb_dlpno_mp2::local_fit::Slab;
use fb_dlpno_mp2_gradient::frozen::PairInputs;
use fb_dlpno_mp2_gradient::local_fit::exchange_block_adjoint;
use fb_dlpno_mp2_gradient::pairs::{ASYMMETRY, PnoResponse};
use fb_dlpno_mp2_gradient::pao::{PaosAdjoint, invariant_domain_adjoint};
use fb_dlpno_mp2_gradient::pno::Input;
use rayon::prelude::*;

use crate::adjoint::{AmplitudesAdjoint, BlocksAdjoint, SpacesAdjoint};
use crate::blocks::{SourceAdjoint, blocks_adjoint, slab_adjoint};
use crate::energy::pair_energy_adjoint;
use crate::frozen::{Frozen, PairStage};
use crate::lambda::Multipliers;
use crate::pno::{self, KeptSpace, Own, SpaceDiagnostics, pair_adjoint};
use crate::residual::{self, Set};
use crate::spaces::{OrbitalsAdjoint, orbitals_adjoint};

/// Whether a weak pair's fixed amplitudes answer a change of what they are
/// made from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeakResponse {
    /// The derivative of the frozen energy.
    #[default]
    Relaxed,
    /// The multipliers `λ_w` left out: the strong pairs read constants.
    Unrelaxed,
}

/// What [`pairs_adjoint`] takes in beside the partials at fixed amplitudes
/// and spaces. The default is the derivative of the frozen energy; with
/// anything off the result is no energy's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Response {
    /// The pairs' PNOs and the singles spaces.
    pub pno: pno::Response,
    /// The weak pairs' amplitudes.
    pub weak: WeakResponse,
}

/// The adjoints of the pair stage's inputs, and what each pair's step met.
#[derive(Clone, Debug)]
pub struct PairsAdjoint {
    /// Of `(i μ̃|K)`, `(μ̃ ν̃|K)` and `(i j|K)`, and of the packed metric: an
    /// off-diagonal element of a packed one is the sum of both orders.
    pub source: SourceAdjoint,
    /// `S̃̄` and `F̃̄`, symmetric. `coefficients` is zero: the pair stage does
    /// not read `P̃`, the transformations' adjoints fill it.
    pub paos: PaosAdjoint,
    /// `F̄_ij`, `n × n`, symmetric.
    pub fock: Vec<f64>,
    /// One per pair, in the order of `Frozen::mp2.pairs`.
    pub diagnostics: Vec<PairDiagnostics>,
}

/// One pair's numbers for the close-out and the tests. Each asymmetry is
/// relative, and at most [`ASYMMETRY`] where [`pairs_adjoint`] holds it.
#[derive(Clone, Copy, Debug)]
pub struct PairDiagnostics {
    /// The pair's PNOs.
    pub pair: SpaceDiagnostics,
    /// A diagonal pair's singles space.
    pub single: Option<SpaceDiagnostics>,
    /// What `pao::invariant_domain_adjoint` returned.
    pub domain_asymmetry: f64,
    /// What `blocks::blocks_adjoint` returned, a diagonal pair's the larger
    /// of its two sets'.
    pub fit_asymmetry: f64,
}

/// One task's sums over the fitted sets.
struct Unfitted {
    source: SourceAdjoint,
    /// `Q̄` of each set's space from its integrals, and M's asymmetry.
    sets: Vec<(Set, Vec<f64>, f64)>,
    /// The energy's partials: the overlaps', and a `t̄` no one reads here.
    spaces: SpacesAdjoint,
    t_bar: AmplitudesAdjoint,
}

/// One task's sums over the pairs.
struct Share {
    source: SourceAdjoint,
    paos: PaosAdjoint,
    fock: Vec<f64>,
    diagnostics: Vec<PairDiagnostics>,
}

/// The adjoint of the frozen energy with respect to `inputs` and `like`,
/// `stage` being `pair_stage(frozen, inputs, like, …)` and `multipliers`
/// `lambda::solve` of its equations at its amplitudes.
///
/// It relies on both being converged: either residual is an error of the
/// result, to first order, and what it leaves antisymmetric in a space or a
/// domain is refused above `mp2_gradient::pairs::ASYMMETRY`, 1e-8. A
/// `response` that is not whole breaks the symmetry of the pairs it touches,
/// which are then not held to it.
///
/// # Errors
///
/// `Error::numerical`, naming the pair or the domain: an occupation or an
/// overlap eigenvalue degenerate across its frozen cut, an antisymmetric
/// part above that bound (the amplitudes or the multipliers are not
/// converged enough), or an eigendecomposition not converging.
#[debug_requires(eq!(stage.pairs.len(), frozen.mp2.pairs.len()), "stage is frozen's")]
#[debug_requires(eq!(inputs.slabs.len(), frozen.mp2.n_lmo()), "one slab per LMO")]
#[debug_requires(eq!(multipliers.weak.len(), stage.pairs.len()), "the multipliers are the stage's")]
pub fn pairs_adjoint(
    frozen: &Frozen,
    inputs: &PairInputs,
    like: &PairIntegrals,
    stage: &PairStage,
    multipliers: &Multipliers,
    response: Response,
) -> Result<PairsAdjoint> {
    let (equations, t) = (&stage.equations, &stage.solution.amplitudes);
    let bases = &equations.bases;
    let source = Source {
        metric: &inputs.metric,
        slabs: &inputs.slabs,
        like,
    };

    // The residual at λ, each set's undressed adjoint through the fit as it
    // comes, the energy's beside it.
    let state = || Unfitted {
        source: SourceAdjoint::zeros(&source),
        sets: Vec::new(),
        spaces: SpacesAdjoint::zeros(bases),
        t_bar: AmplitudesAdjoint::zeros(bases),
    };
    let sink = |out: &mut Unfitted, set: Set, mut bar: BlocksAdjoint, x: &[f64]| {
        let (space, blocks) = match set {
            Set::Pair(p) => {
                let to = Some((&mut bar, &mut out.spaces));
                pair_energy_adjoint(equations, p, t, &mut out.t_bar, to);
                (&bases.pair[p], &equations.pairs[p].0)
            }
            Set::Single(i) => (&bases.single[i], &equations.singles[i].0),
        };
        let mut q_bar = vec![0.0; space.q.len()];
        let to = &mut out.source;
        let asymmetry = blocks_adjoint(&source, space, blocks, x, &bar, to, &mut q_bar);
        out.sets.push((set, q_bar, asymmetry));
    };
    let point = residual::Point::new(equations, t);
    let (residual, states) = point.adjoint(&multipliers.lambda, state, sink)?;

    let mut spaces = residual.spaces;
    let mut q_bar = OrbitalsAdjoint::zeros(bases);
    let mut fit_asymmetry = vec![0.0_f64; stage.pairs.len()];
    let mut diagonal = vec![0; bases.n_lmo];
    for (p, &[i, j]) in bases.pairs.iter().enumerate() {
        if i == j {
            diagonal[i] = p;
        }
    }
    let mut total = SourceAdjoint::zeros(&source);
    for state in states {
        add_source(&mut total, &state.source);
        spaces.add(&state.spaces);
        for (set, of, asymmetry) in state.sets {
            let (p, q_bar) = match set {
                Set::Pair(p) => (p, &mut q_bar.pair[p]),
                Set::Single(i) => (diagonal[i], &mut q_bar.single[i]),
            };
            add(q_bar, 1.0, &of);
            held(bases.pairs[p], "a fitted set's rotation", asymmetry, stage)?;
            fit_asymmetry[p] = fit_asymmetry[p].max(asymmetry);
        }
    }
    for (i, values_bar) in residual.slabs.iter().enumerate() {
        let slab_bar = &mut total.fit.slabs[i];
        let to = &mut q_bar.single[i];
        slab_adjoint(&source, i, &bases.single[i], values_bar, slab_bar, to);
    }

    // Every overlap and Fock block, and Q̄ is whole.
    let mut paos = PaosAdjoint::zeros(frozen.mp2.nao());
    orbitals_adjoint(bases, &inputs.paos, &spaces, &mut q_bar, &mut paos);

    // A pair at a time to its domain and its exchange block, one accumulator
    // a task over every `tasks`-th pair: the same to the bit from run to run
    // on as many threads.
    let pass = Pass {
        frozen,
        inputs,
        stage,
        multipliers,
        q_bar: &q_bar,
        fit_asymmetry: &fit_asymmetry,
        slabs: inputs.slabs.iter().map(borrowed).collect(),
        response,
    };
    let tasks = rayon::current_num_threads().clamp(1, stage.pairs.len().max(1));
    let shares: Vec<Share> = (0..tasks)
        .into_par_iter()
        .map(|first| {
            let mut out = Share {
                source: SourceAdjoint::zeros(&source),
                paos: PaosAdjoint::zeros(frozen.mp2.nao()),
                fock: vec![0.0; inputs.fock.len()],
                diagnostics: Vec::new(),
            };
            for p in (first..stage.pairs.len()).step_by(tasks) {
                pass.pair(p, &mut out)?;
            }
            Ok(out)
        })
        .collect::<Result<_>>()?;
    let diagnostics = (0..stage.pairs.len())
        .map(|p| shares[p % tasks].diagnostics[p / tasks])
        .collect();
    let mut fock = residual.lmo_fock;
    for share in &shares {
        add_source(&mut total, &share.source);
        add(&mut paos.overlap, 1.0, &share.paos.overlap);
        add(&mut paos.fock, 1.0, &share.paos.fock);
        add(&mut fock, 1.0, &share.fock);
    }
    let n = bases.n_lmo;
    Ok(PairsAdjoint {
        source: total,
        paos,
        fock: (0..n * n)
            .map(|at| 0.5 * (fock[at] + fock[at / n + n * (at % n)]))
            .collect(),
        diagnostics,
    })
}

/// What every pair's step reads.
struct Pass<'a> {
    frozen: &'a Frozen,
    inputs: &'a PairInputs,
    stage: &'a PairStage,
    multipliers: &'a Multipliers,
    q_bar: &'a OrbitalsAdjoint,
    fit_asymmetry: &'a [f64],
    slabs: Vec<Slab<'a>>,
    response: Response,
}

impl Pass<'_> {
    /// Pair `p`, from its spaces' `Q̄` and its own energy to the inputs.
    fn pair(&self, p: usize, out: &mut Share) -> Result<()> {
        let (stage, response) = (self.stage, self.response);
        let pair @ [i, j] = self.frozen.mp2.domains.pairs[p];
        let (state, n_lmo) = (&stage.pairs[p], self.frozen.mp2.n_lmo());
        let (ii, jj) = (i * (n_lmo + 1), j * (n_lmo + 1));
        let (domain, pnos) = (&state.domain, &state.pno.pnos);
        let at = pno::Point {
            input: Input {
                pair,
                exchange: &state.exchange,
                energies: &domain.energies,
                f_ii: self.inputs.fock[ii],
                f_jj: self.inputs.fock[jj],
            },
            transform: &domain.transform,
            fitted: &state.fitted,
        };

        // A weak pair's multiplier, and whether its amplitudes answer.
        let zeros = vec![0.0; pnos.len().pow(2)];
        let weak = self.multipliers.weak[p].as_ref();
        let answers = weak.is_none() || response.weak == WeakResponse::Relaxed;
        let own = match weak {
            None => Own::Strong,
            Some(of) if answers => {
                out.fock[ii] += of.element;
                out.fock[jj] += of.element;
                Own::Weak {
                    exchange: &of.exchange,
                    fock: &of.fock,
                }
            }
            Some(_) => Own::Weak {
                exchange: &zeros,
                fock: &zeros,
            },
        };
        let kept = KeptSpace {
            pnos,
            q_bar: &self.q_bar.pair[p],
        };
        let single = (i == j).then(|| KeptSpace {
            pnos: &stage.singles[i],
            q_bar: &self.q_bar.single[i],
        });
        let bar = pair_adjoint(&at, kept, single, own, response.pno)?;
        out.fock[ii] += bar.f_ii;
        out.fock[jj] += bar.f_jj;
        if answers {
            held(
                pair,
                "dᵀ d̄ over the kept PNOs",
                bar.pair.kept_asymmetry,
                stage,
            )?;
        }
        if let Some(of) = &bar.single {
            let what = "dᵀ d̄ over the singles space";
            held(pair, what, of.kept_asymmetry, stage)?;
        }

        let domain_asymmetry = invariant_domain_adjoint(
            &self.inputs.paos,
            domain,
            &bar.transform,
            &bar.fock,
            &mut out.paos,
        )?;
        // PNOs fixed in the PAOs do not turn with them.
        let relaxed = PnoResponse::Relaxed;
        let turns = response.pno.pair == relaxed && (i != j || response.pno.single == relaxed);
        if answers && turns {
            held(pair, "the domain's rotation", domain_asymmetry, stage)?;
        }
        exchange_block_adjoint(
            pair,
            &self.slabs,
            &domain.paos,
            self.frozen.mp2.domains.pair_aux.row(p),
            &self.inputs.metric,
            &bar.exchange,
            &mut out.source.fit,
        )?;
        out.diagnostics.push(PairDiagnostics {
            pair: bar.pair,
            single: bar.single,
            domain_asymmetry,
            fit_asymmetry: self.fit_asymmetry[p],
        });
        Ok(())
    }
}

/// An error unless `asymmetry`, that of `what`, is at most [`ASYMMETRY`]; a
/// NaN is one.
fn held([i, j]: [usize; 2], what: &str, asymmetry: f64, stage: &PairStage) -> Result<()> {
    if asymmetry <= ASYMMETRY {
        return Ok(());
    }
    Err(Error::numerical(format!(
        "pair ({i}, {j}): {what} has a relative antisymmetric part of {asymmetry:e}, above \
         {ASYMMETRY:e}, at a residual of {:e}: the amplitudes or the multipliers are not \
         converged",
        stage.solution.residual
    )))
}

fn borrowed(slab: &fb_dlpno_mp2::transform::Slab) -> Slab<'_> {
    Slab {
        values: &slab.values,
        paos: &slab.paos,
        aux: &slab.aux,
    }
}

/// `x += y`.
fn add_source(x: &mut SourceAdjoint, y: &SourceAdjoint) {
    for (x, y) in x.fit.slabs.iter_mut().zip(&y.fit.slabs) {
        add(x, 1.0, y);
    }
    add(&mut x.fit.metric, 1.0, &y.fit.metric);
    let like = |x: &mut LikePairs, y: &LikePairs| {
        for (x, y) in x.shells.iter_mut().zip(&y.shells) {
            add(&mut x.values, 1.0, &y.values);
        }
    };
    like(&mut x.like.pao, &y.like.pao);
    like(&mut x.like.lmo, &y.like.lmo);
}
