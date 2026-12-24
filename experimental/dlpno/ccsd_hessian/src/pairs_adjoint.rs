//! The pair stage backwards to first order (#6596; `../README.md`, "The CCSD
//! Hessian", "The pair stage backwards, to first order"): the derivative along
//! v of `fb_dlpno_ccsd_gradient::pairs::pairs_adjoint`, its steps in its
//! order, each replaced by its module's tangent. It has no equation of its
//! own.
//!
//! - [`Point`]: what no direction changes, the spaces' `S̄`, `f̄` and `Q̄` at
//!   the reference's amplitudes and multipliers. One a reference.
//! - [`Point::tangent`]: along one direction, from its `t^v` (in the
//!   residual's `Along`), its [`MultipliersTangent`] and `pair_stage`'s
//!   tangent. Nothing is solved here.
//!
//! The dropped pairs are not here, as they are not in `pairs_adjoint`: their
//! pass is `crude`'s, added to the orbital stage's inputs' adjoints.
//! `notes/pairs_adjoint.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::energy::Amplitudes;
use fb_dlpno_ccsd::linalg::add;
use fb_dlpno_ccsd::pno_integrals::{PairBlocks, Source, Space};
use fb_dlpno_ccsd::transform_vv::{LikePairs, PairIntegrals};
use fb_dlpno_ccsd_gradient::adjoint::{AmplitudesAdjoint, BlocksAdjoint, SpacesAdjoint};
use fb_dlpno_ccsd_gradient::blocks::{SourceAdjoint, blocks_adjoint, slab_adjoint};
use fb_dlpno_ccsd_gradient::energy::{WeakAdjoint, pair_energy_adjoint};
use fb_dlpno_ccsd_gradient::frozen::{Frozen, PairStage};
use fb_dlpno_ccsd_gradient::lambda::Multipliers;
use fb_dlpno_ccsd_gradient::pairs::{PairDiagnostics, PairsAdjoint, Response, WeakResponse};
use fb_dlpno_ccsd_gradient::pno::{self, KeptSpace, Own};
use fb_dlpno_ccsd_gradient::residual::{self as gradient, Set};
use fb_dlpno_ccsd_gradient::spaces::{OrbitalsAdjoint, orbitals_adjoint};
use fb_dlpno_mp2_gradient::frozen::PairInputs;
use fb_dlpno_mp2_gradient::pao::PaosAdjoint;
use fb_dlpno_mp2_gradient::pno::Input;
use fb_dlpno_mp2_hessian::domain_adjoint::invariant_domain_adjoint_tangent;
use fb_dlpno_mp2_hessian::pairs_adjoint::ASYMMETRY;
use rayon::prelude::*;

use crate::blocks::{FittedSet, blocks_adjoint_tangent, slab_adjoint_tangent};
use crate::energy::pair_energy_adjoint_tangent;
use crate::pair_stage::{PairInputsTangent, PairStageTangent};
use crate::pno::{KeptSpaceTangent, PointTangent, pair_adjoint_tangent};
use crate::residual::{Along, Reverse};
use crate::spaces::orbitals_adjoint_tangent;

/// The multipliers along v, whoever solved for them.
#[derive(Clone, Copy, Debug)]
pub struct MultipliersTangent<'a> {
    /// `λ^v` of the singles and the strong pairs, `lambda::solve`'s. `None`
    /// is zero, the interchange's: the result then lacks `⟨λ^v, R^{(x)}⟩`,
    /// is no derivative of its own, and its antisymmetric parts are reported
    /// but not held.
    pub lambda: Option<&'a Amplitudes>,
    /// Per pair, a weak one's `λ_w^v` and what it makes, `None` for a strong
    /// one: `lambda::weak_tangent`'s at that `λ^v`.
    pub weak: &'a [Option<WeakAdjoint>],
}

impl<'a> From<&'a Multipliers> for MultipliersTangent<'a> {
    /// `lambda::solve`'s answer.
    fn from(solved: &'a Multipliers) -> Self {
        MultipliersTangent {
            lambda: Some(&solved.lambda),
            weak: &solved.weak,
        }
    }
}

/// The pair stage at its converged amplitudes and multipliers, with the
/// adjoints that every direction's tangent multiplies.
#[derive(Debug)]
pub struct Point<'a> {
    frozen: &'a Frozen,
    inputs: &'a PairInputs,
    like: &'a PairIntegrals,
    stage: &'a PairStage,
    multipliers: &'a Multipliers,
    /// Of the overlaps and Fock blocks, whole.
    spaces: SpacesAdjoint,
    /// `Q̄` of every space, whole.
    q_bar: OrbitalsAdjoint,
}

/// One task's sums over the fitted sets at the reference.
struct Still {
    /// The gradient's, which no tangent reads.
    unread: SourceAdjoint,
    sets: Vec<(Set, Vec<f64>)>,
    spaces: SpacesAdjoint,
    t_bar: AmplitudesAdjoint,
}

/// One task's sums over the fitted sets along v.
struct Unfitted {
    source: SourceAdjoint,
    /// `Q̄^v` of each set's space from its integrals, and `M^v`'s asymmetry.
    sets: Vec<(Set, Vec<f64>, f64)>,
    /// The energy's partials': the overlaps' at rest, which [`Point`] has
    /// already, and along v, and a `t̄` and `t̄^v` no one reads here.
    unread: SpacesAdjoint,
    spaces: SpacesAdjoint,
    t_bar: AmplitudesAdjoint,
}

/// One task's sums over the pairs along v.
struct Share {
    source: SourceAdjoint,
    paos: PaosAdjoint,
    fock: Vec<f64>,
    diagnostics: Vec<PairDiagnostics>,
}

impl<'a> Point<'a> {
    /// The reverse pass of `pairs_adjoint(frozen, inputs, like, stage,
    /// multipliers, ..)` down to every space's `Q̄`, `stage` and
    /// `multipliers` being converged, as that call demands.
    ///
    /// # Errors
    ///
    /// `Error::unsupported` if the equations' `f_cut` is not zero.
    #[debug_requires(eq!(stage.pairs.len(), frozen.mp2.pairs.len()), "stage is frozen's")]
    #[debug_requires(eq!(inputs.slabs.len(), frozen.mp2.n_lmo()), "one slab per LMO")]
    #[debug_requires(eq!(multipliers.weak.len(), stage.pairs.len()), "the multipliers are the stage's")]
    pub fn new(
        frozen: &'a Frozen,
        inputs: &'a PairInputs,
        like: &'a PairIntegrals,
        stage: &'a PairStage,
        multipliers: &'a Multipliers,
    ) -> Result<Point<'a>> {
        let (equations, t) = (&stage.equations, &stage.solution.amplitudes);
        let bases = &equations.bases;
        let source = Source {
            metric: &inputs.metric,
            slabs: &inputs.slabs,
            like,
        };
        let state = || Still {
            unread: SourceAdjoint::zeros(&source),
            sets: Vec::new(),
            spaces: SpacesAdjoint::zeros(bases),
            t_bar: AmplitudesAdjoint::zeros(bases),
        };
        let sink = |out: &mut Still, set: Set, mut bar: BlocksAdjoint, x: &[f64]| {
            if let Set::Pair(p) = set {
                let to = Some((&mut bar, &mut out.spaces));
                pair_energy_adjoint(equations, p, t, &mut out.t_bar, to);
            }
            let (space, blocks) = undressed(stage, set);
            let mut q_bar = vec![0.0; space.q.len()];
            let to = &mut out.unread;
            // The gradient holds its asymmetry.
            let _ = blocks_adjoint(&source, space, blocks, x, &bar, to, &mut q_bar);
            out.sets.push((set, q_bar));
        };
        let point = gradient::Point::new(equations, t);
        let (residual, states) = point.adjoint(&multipliers.lambda, state, sink)?;

        let mut spaces = residual.spaces;
        let mut q_bar = OrbitalsAdjoint::zeros(bases);
        for state in &states {
            spaces.add(&state.spaces);
            for (set, of) in &state.sets {
                add(orbitals_of(&mut q_bar, *set), 1.0, of);
            }
        }
        for (i, values_bar) in residual.slabs.iter().enumerate() {
            let mut unread = vec![0.0; inputs.slabs[i].values.len()];
            let to = &mut q_bar.single[i];
            slab_adjoint(&source, i, &bases.single[i], values_bar, &mut unread, to);
        }
        let mut unread = PaosAdjoint::zeros(frozen.mp2.nao());
        orbitals_adjoint(bases, &inputs.paos, &spaces, &mut q_bar, &mut unread);
        Ok(Point {
            frozen,
            inputs,
            like,
            stage,
            multipliers,
            spaces,
            q_bar,
        })
    }

    /// `pairs_adjoint`'s derivative along `inputs_v`, in its type: each field
    /// the field's derivative, and of `diagnostics` the antisymmetric parts
    /// those of the tangents, each over the larger of its own terms and the
    /// gradient's.
    ///
    /// `stage_v` is `pair_stage_tangent`'s along `inputs_v`; `reverse` is of
    /// this stage's equations at its amplitudes and this point's multipliers;
    /// `along` is its point's along `t^v`, a weak pair's in it, and
    /// `stage_v.inputs()`. It relies on `t^v` and `λ^v` being converged: their
    /// residuals are errors of the result, to first order.
    ///
    /// A `response` that is not whole leaves its part out of the tangent
    /// alone, which is then no derivative: what a check must see.
    ///
    /// # Errors
    ///
    /// `Error::numerical`, naming the pair, for an antisymmetric part above
    /// `mp2_hessian::pairs_adjoint::ASYMMETRY`, 1e-6, of `(dᵀ d̄)^v` over
    /// either cut, of a domain's rotation or of a fitted set's: `t^v` or `λ^v`
    /// is not converged enough. Nothing is held at `λ^v` left out, or with a
    /// `response` that is not whole. `Error::unsupported` if the equations'
    /// `f_cut` is not zero.
    #[debug_requires(inputs_v.matches(self.inputs, self.like), "inputs_v is laid out as inputs")]
    #[debug_requires(eq!(stage_v.pairs.len(), self.stage.pairs.len()), "stage_v is the stage's")]
    #[debug_requires(eq!(multipliers_v.weak.len(), self.stage.pairs.len()), "each pair has its place")]
    pub fn tangent(
        &self,
        inputs_v: &PairInputsTangent,
        stage_v: &PairStageTangent,
        (reverse, along): (&Reverse<'_>, &Along<'_>),
        multipliers_v: MultipliersTangent<'_>,
        response: Response,
    ) -> Result<PairsAdjoint> {
        let (inputs, stage) = (self.inputs, self.stage);
        let bases = &stage.equations.bases;
        let source = Source {
            metric: &inputs.metric,
            slabs: &inputs.slabs,
            like: self.like,
        };
        let slabs_v = inputs_v.slabs(inputs);
        let source_v = inputs_v.source(&slabs_v);
        let held = Held {
            pairs: &bases.pairs,
            on: multipliers_v.lambda.is_some() && response == Response::default(),
        };

        // The residual at λ and λ^v, each set's undressed adjoints through the
        // fit as they come, the energy's beside them.
        let state = || Unfitted {
            source: SourceAdjoint::zeros(&source),
            sets: Vec::new(),
            unread: SpacesAdjoint::zeros(bases),
            spaces: SpacesAdjoint::zeros(bases),
            t_bar: AmplitudesAdjoint::zeros(bases),
        };
        let sink = |out: &mut Unfitted, set: Set, bars: [BlocksAdjoint; 2], x: [&[f64]; 2]| {
            let [mut bar, mut bar_v] = bars;
            let (space, blocks) = undressed(stage, set);
            let (q_v, blocks_v) = match set {
                Set::Pair(p) => (&stage_v.orbitals.pair[p], &stage_v.blocks[p]),
                Set::Single(i) => (&stage_v.orbitals.single[i], &stage_v.single_blocks[i]),
            };
            if let Set::Pair(p) = set {
                self.energy(p, along.t, stage_v, [&mut bar, &mut bar_v], out);
            }
            let at = FittedSet {
                source,
                q: &space.q,
                blocks,
                x: x[0],
            };
            let at_v = FittedSet {
                source: source_v,
                q: q_v,
                blocks: blocks_v,
                x: x[1],
            };
            let mut q_bar_v = vec![0.0; space.q.len()];
            let (bars, to) = ([&bar, &bar_v], &mut out.source);
            let asymmetry = blocks_adjoint_tangent(space, &at, &at_v, bars, to, &mut q_bar_v);
            out.sets.push((set, q_bar_v, asymmetry));
        };
        let (residual, states) =
            reverse.adjoint_tangent(along, multipliers_v.lambda, state, sink)?;

        let mut spaces_v = residual.spaces;
        let mut q_bar_v = OrbitalsAdjoint::zeros(bases);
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
            spaces_v.add(&state.spaces);
            for (set, of, asymmetry) in state.sets {
                add(orbitals_of(&mut q_bar_v, set), 1.0, &of);
                let p = match set {
                    Set::Pair(p) => p,
                    Set::Single(i) => diagonal[i],
                };
                held.symmetric(p, "a fitted set's rotation", asymmetry)?;
                fit_asymmetry[p] = fit_asymmetry[p].max(asymmetry);
            }
        }
        for (i, values_bar_v) in residual.slabs.iter().enumerate() {
            slab_adjoint_tangent(
                &source,
                &source_v,
                i,
                &bases.single[i],
                &stage_v.orbitals.single[i],
                [&reverse.value().slabs[i], values_bar_v],
                &mut total.fit.slabs[i],
                &mut q_bar_v.single[i],
            );
        }

        // Every overlap and Fock block, and Q̄^v is whole.
        let mut paos = PaosAdjoint::zeros(self.frozen.mp2.nao());
        orbitals_adjoint_tangent(
            bases,
            &inputs.paos,
            &stage_v.orbitals,
            inputs_v.mp2.paos(),
            [&self.spaces, &spaces_v],
            &mut q_bar_v,
            &mut paos,
        );

        // A pair at a time to its domain and its exchange block, one
        // accumulator a task over every `tasks`-th pair: the same to the bit
        // from run to run on as many threads.
        let pass = Pass {
            point: self,
            inputs_v,
            stage_v,
            multipliers_v,
            q_bar_v: &q_bar_v,
            fit_asymmetry: &fit_asymmetry,
            response,
            held,
        };
        let tasks = rayon::current_num_threads().clamp(1, stage.pairs.len().max(1));
        let shares: Vec<Share> = (0..tasks)
            .into_par_iter()
            .map(|first| {
                let mut out = Share {
                    source: SourceAdjoint::zeros(&source),
                    paos: PaosAdjoint::zeros(self.frozen.mp2.nao()),
                    fock: vec![0.0; inputs.fock.len()],
                    diagnostics: Vec::new(),
                };
                for p in (first..stage.pairs.len()).step_by(tasks) {
                    pass.pair(p, &mut out)?;
                }
                Ok(out)
            })
            .collect::<Result<_>>()?;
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
            diagnostics: (0..stage.pairs.len())
                .map(|p| shares[p % tasks].diagnostics[p / tasks])
                .collect(),
        })
    }

    /// Pair `p`'s energy's partials into its set's `[B̄, B̄^v]`, and into
    /// `out` the overlaps'.
    fn energy(
        &self,
        p: usize,
        t_v: &Amplitudes,
        stage_v: &PairStageTangent,
        [bar, bar_v]: [&mut BlocksAdjoint; 2],
        out: &mut Unfitted,
    ) {
        let (equations, t) = (&self.stage.equations, &self.stage.solution.amplitudes);
        let to = Some((bar, &mut out.unread));
        pair_energy_adjoint(equations, p, t, &mut out.t_bar, to);
        // It reads the undressed B_kc alone.
        let blocks_v = BlocksAdjoint {
            ov: stage_v.blocks[p].ov.clone(),
            ..BlocksAdjoint::zeros(0, 0, 0)
        };
        let v = (&blocks_v, &stage_v.overlaps);
        let to = Some((bar_v, &mut out.spaces));
        pair_energy_adjoint_tangent(equations, p, v, [t, t_v], &mut out.t_bar, to);
    }
}

/// Which antisymmetric parts are held to [`ASYMMETRY`].
struct Held<'a> {
    pairs: &'a [[usize; 2]],
    on: bool,
}

impl Held<'_> {
    /// An error unless `asymmetry`, that of `what` of pair `p`, is within the
    /// bound; a NaN is one.
    fn symmetric(&self, p: usize, what: &str, asymmetry: f64) -> Result<()> {
        if asymmetry <= ASYMMETRY || !self.on {
            return Ok(());
        }
        let [i, j] = self.pairs[p];
        Err(Error::numerical(format!(
            "pair ({i}, {j}): the derivative of {what} has a relative antisymmetric part of \
             {asymmetry:e}, above {ASYMMETRY:e}: the first-order amplitudes or multipliers are \
             not converged"
        )))
    }
}

/// What every pair's step reads.
struct Pass<'a> {
    point: &'a Point<'a>,
    inputs_v: &'a PairInputsTangent,
    stage_v: &'a PairStageTangent,
    multipliers_v: MultipliersTangent<'a>,
    q_bar_v: &'a OrbitalsAdjoint,
    fit_asymmetry: &'a [f64],
    response: Response,
    held: Held<'a>,
}

impl Pass<'_> {
    /// Pair `p`, from its spaces' `Q̄^v` and its own energy to the inputs.
    fn pair(&self, p: usize, out: &mut Share) -> Result<()> {
        let Point {
            frozen,
            inputs,
            stage,
            multipliers,
            q_bar,
            ..
        } = self.point;
        let pair @ [i, j] = frozen.mp2.domains.pairs[p];
        let (state, state_v) = (&stage.pairs[p], &self.stage_v.pairs[p]);
        let n_lmo = frozen.mp2.n_lmo();
        let (ii, jj) = (i * (n_lmo + 1), j * (n_lmo + 1));
        let (domain, pnos) = (&state.domain, &state.pno.pnos);
        let at = pno::Point {
            input: Input {
                pair,
                exchange: &state.exchange,
                energies: &domain.energies,
                f_ii: inputs.fock[ii],
                f_jj: inputs.fock[jj],
            },
            transform: &domain.transform,
            fitted: &state.fitted,
        };
        let at_v = PointTangent {
            input: &state_v.input,
            transform: &state_v.domain.transform,
            fitted: &state_v.fitted,
        };

        // A weak pair's multiplier and its derivative.
        let zeros = vec![0.0; pnos.len().pow(2)];
        let answers = self.response.weak == WeakResponse::Relaxed;
        let weak = multipliers.weak[p].as_ref();
        let own = match weak.zip(self.multipliers_v.weak[p].as_ref()) {
            None => [Own::Strong; 2],
            Some((of, of_v)) => {
                let along = if answers {
                    out.fock[ii] += of_v.element;
                    out.fock[jj] += of_v.element;
                    [&of_v.exchange[..], &of_v.fock]
                } else {
                    [&zeros[..], &zeros]
                };
                [[&of.exchange[..], &of.fock], along]
                    .map(|[exchange, fock]| Own::Weak { exchange, fock })
            }
        };
        let kept = KeptSpaceTangent {
            space: KeptSpace {
                pnos,
                q_bar: &q_bar.pair[p],
            },
            cut: &state_v.spaces.pair,
            q_bar: &self.q_bar_v.pair[p],
        };
        let single = state_v.spaces.single.as_ref().map(|cut| KeptSpaceTangent {
            space: KeptSpace {
                pnos: &stage.singles[i],
                q_bar: &q_bar.single[i],
            },
            cut,
            q_bar: &self.q_bar_v.single[i],
        });
        let amplitudes = &state_v.spaces.amplitudes;
        let of_pno = self.response.pno;
        let bar = pair_adjoint_tangent(&at, &at_v, amplitudes, kept, single, own, of_pno);
        let (still, along) = (&bar.still, &bar.along);
        out.fock[ii] += along.f_ii;
        out.fock[jj] += along.f_jj;
        let of_pair = along.pair.kept_asymmetry;
        self.held.symmetric(p, "dᵀ d̄ over the PNOs", of_pair)?;
        if let Some(of) = &along.single {
            let what = "dᵀ d̄ over the singles space";
            self.held.symmetric(p, what, of.kept_asymmetry)?;
        }

        let domain_asymmetry = invariant_domain_adjoint_tangent(
            &inputs.paos,
            self.inputs_v.mp2.paos(),
            domain,
            &state_v.domain,
            [&still.transform, &along.transform],
            [&still.fock, &along.fock],
            &mut out.paos,
        );
        self.held
            .symmetric(p, "the domain's rotation", domain_asymmetry)?;
        state_v.fit.exchange_block_adjoint_tangent(
            &self.inputs_v.mp2.slabs,
            &self.inputs_v.mp2.metric,
            [&still.exchange, &along.exchange],
            &mut out.source.fit,
        );
        out.diagnostics.push(PairDiagnostics {
            pair: along.pair,
            single: along.single,
            domain_asymmetry,
            fit_asymmetry: self.fit_asymmetry[p],
        });
        Ok(())
    }
}

/// A set's space and undressed blocks.
fn undressed(stage: &PairStage, set: Set) -> (&Space, &PairBlocks) {
    let equations = &stage.equations;
    match set {
        Set::Pair(p) => (&equations.bases.pair[p], &equations.pairs[p].0),
        Set::Single(i) => (&equations.bases.single[i], &equations.singles[i].0),
    }
}

/// The array of `set`'s space.
fn orbitals_of(of: &mut OrbitalsAdjoint, set: Set) -> &mut Vec<f64> {
    match set {
        Set::Pair(p) => &mut of.pair[p],
        Set::Single(i) => &mut of.single[i],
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
