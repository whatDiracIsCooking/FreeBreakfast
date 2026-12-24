//! The pair stage to first order (#6593; `../README.md`, "The CCSD Hessian",
//! "The spaces to first order"): the derivative along v of
//! `fb_dlpno_ccsd_gradient::frozen::pair_stage`, from its inputs' tangents to
//! the residual's.
//!
//! - [`PairInputsTangent`]: the stage's inputs along v; the orbital stage's
//!   tangent fills it.
//! - [`pair_stage_tangent`]: one rayon task a pair for the domain, the local
//!   fit, the PNOs with a diagonal pair's singles space, and the pair's share
//!   of `E_weak^v` or `ΔE_PNO^v`; then every overlap and Fock block, every
//!   fitted set and the singles' slabs.
//! - [`PairStageTangent`]: all of it, which is what the stage's adjoint's
//!   tangent reads. [`PairStageTangent::inputs`] is what the residual's does.
//!
//! The amplitudes, a weak pair's too, are not here: the stage's equations are
//! what this ends at. `notes/pair_stage.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_ccsd::pno_integrals::{PairBlocks, Source};
use fb_dlpno_ccsd::transform_vv::{LikePairs, PairIntegrals};
use fb_dlpno_ccsd_gradient::adjoint::SpacesAdjoint;
use fb_dlpno_ccsd_gradient::frozen::{Frozen, PairStage};
use fb_dlpno_ccsd_gradient::pno::{Point, pao_energy};
use fb_dlpno_ccsd_gradient::spaces::OrbitalsAdjoint;
use fb_dlpno_mp2::local_fit;
use fb_dlpno_mp2::transform::Slab;
use fb_dlpno_mp2_gradient::frozen::PairInputs;
use fb_dlpno_mp2_gradient::pno::{Input, InputAdjoint};
use fb_dlpno_mp2_hessian::domain::{DomainTangent, domain_tangent};
use fb_dlpno_mp2_hessian::local_fit::PairFit;
use fb_dlpno_mp2_hessian::pair_stage as mp2;
use fb_dlpno_mp2_hessian::pno::{PnoInputTangent, correction_tangent};
use rayon::prelude::*;

use crate::blocks::{blocks_tangent, slab_tangent};
use crate::pno::{PairTangent, PointTangent, input_tangent, pair_tangent};
use crate::residual::InputsTangent;
use crate::spaces::overlaps_tangent;

/// The pair stage's inputs along v, each field in the layout of what it is
/// the derivative of.
#[derive(Clone, Debug)]
pub struct PairInputsTangent {
    /// `(i μ̃|K)^v`, `S̃^v`, `F̃^v`, `F_ij^v` and `V^v`.
    pub mp2: mp2::PairInputsTangent,
    /// `(μ̃ ν̃|K)^v` and `(i j|K)^v`, over `like`'s own lists.
    pub like: PairIntegrals,
}

impl PairInputsTangent {
    /// Every field has the length of `inputs`' or `like`'s.
    #[must_use]
    pub fn matches(&self, inputs: &PairInputs, like: &PairIntegrals) -> bool {
        let agree = |v: &LikePairs, x: &LikePairs| {
            let sizes = |x: &LikePairs| -> Vec<usize> {
                x.shells.iter().map(|shell| shell.values.len()).collect()
            };
            sizes(v) == sizes(x)
        };
        self.mp2.matches(inputs)
            && agree(&self.like.pao, &like.pao)
            && agree(&self.like.lmo, &like.lmo)
    }

    /// `(i μ̃|K)^v` over `inputs`' lists: with the metric and `like`, the
    /// [`Source`] that `blocks`' functions take as `source_v`
    /// ([`PairInputsTangent::source`]).
    #[debug_requires(eq!(self.mp2.slabs.len(), inputs.slabs.len()), "one slab per LMO")]
    #[must_use]
    pub fn slabs(&self, inputs: &PairInputs) -> Vec<Slab> {
        let both = inputs.slabs.iter().zip(&self.mp2.slabs);
        both.map(|(slab, v)| Slab {
            paos: slab.paos.clone(),
            aux: slab.aux.clone(),
            values: v.clone(),
        })
        .collect()
    }

    /// The three integral sets and the metric along v, `slabs` being
    /// [`PairInputsTangent::slabs`]'.
    #[must_use]
    pub fn source<'a>(&'a self, slabs: &'a [Slab]) -> Source<'a> {
        Source {
            metric: &self.mp2.metric,
            slabs,
            like: &self.like,
        }
    }
}

/// One pair's state along v, in the frames of `../README.md`: none is the
/// derivative of the state's own basis vectors.
#[derive(Clone, Debug)]
pub struct PairStateTangent {
    /// `T_D^v`, `φ^v` and the domain's cut.
    pub domain: DomainTangent,
    /// The local fit's factor and solved sides, independent of v.
    pub fit: PairFit,
    /// `K^v` in the redundant PAOs, `d × d`.
    pub fitted: Vec<f64>,
    /// The PNO stage's input along v: `k^v`, `φ^v`, `F_ii^v` and `F_jj^v`.
    pub input: PnoInputTangent,
    /// The semicanonical amplitudes and the pair density with their
    /// derivatives, and each kept space: `d^v`, `f^v`, `(dᵀ k d)^v`, `Q^v`
    /// and the cut, the pair's and a diagonal pair's LMO's.
    pub spaces: PairTangent,
}

/// `fb_dlpno_ccsd_gradient::frozen::PairStage` along v at the amplitudes'
/// equations: every list of pairs in the order of `Frozen::mp2.pairs`.
#[derive(Clone, Debug)]
pub struct PairStageTangent {
    /// Each pair's.
    pub pairs: Vec<PairStateTangent>,
    /// Every space's `Q^v`, as `spaces` takes them.
    pub orbitals: OrbitalsAdjoint,
    /// `S^{x,y,v}` of every overlap, and every space's whole `f^v`.
    pub overlaps: SpacesAdjoint,
    /// Per pair, its undressed blocks', the `metric` `L^v`.
    pub blocks: Vec<PairBlocks>,
    /// Per LMO, the same of its set in its singles space.
    pub single_blocks: Vec<PairBlocks>,
    /// `F_ij^v`, `n × n`.
    pub lmo_fock: Vec<f64>,
    /// Per LMO, of `Equations::slabs`' values.
    pub slabs: Vec<Vec<f64>>,
    /// Per pair, `(dᵀ k d)^v` in a weak pair's PNOs, `n × n`, empty for a
    /// strong one: what `amplitudes::solve` takes beside
    /// [`PairStageTangent::inputs`] for the weak pairs' `t^v`.
    pub weak_exchange: Vec<Vec<f64>>,
    /// `E_weak^v`, hartree per unit of v.
    pub e_weak: f64,
    /// `ΔE_PNO^v` of the strong pairs, hartree per unit of v.
    pub delta_e_pno: f64,
}

impl PairStageTangent {
    /// What the residual's tangents read. They make `j^v` of the fitted
    /// Coulomb vector themselves, X being the amplitudes'.
    #[must_use]
    pub fn inputs(&self) -> InputsTangent<'_> {
        InputsTangent {
            pairs: &self.blocks,
            singles: &self.single_blocks,
            spaces: &self.overlaps,
            lmo_fock: &self.lmo_fock,
            slabs: &self.slabs,
        }
    }
}

/// The derivative of `pair_stage(frozen, inputs, like, …)`, `stage`, along
/// `inputs_v`, up to the amplitudes' equations.
///
/// Nothing of `stage`'s solution is read, so it need not be converged.
///
/// # Errors
///
/// `Error::numerical`, naming the pair or the domain's atoms: an occupation
/// or an overlap eigenvalue degenerate across its frozen cut, a local metric
/// block that is not positive definite, or an eigendecomposition not
/// converging.
#[debug_requires(eq!(stage.pairs.len(), frozen.mp2.pairs.len()), "stage is frozen's")]
#[debug_requires(eq!(inputs.slabs.len(), frozen.mp2.n_lmo()), "one slab per LMO")]
#[debug_requires(inputs_v.matches(inputs, like), "inputs_v is laid out as inputs")]
pub fn pair_stage_tangent(
    frozen: &Frozen,
    inputs: &PairInputs,
    like: &PairIntegrals,
    stage: &PairStage,
    inputs_v: &PairInputsTangent,
) -> Result<PairStageTangent> {
    let pass = Pass {
        frozen,
        inputs,
        stage,
        inputs_v: &inputs_v.mp2,
        slabs: inputs.slabs.iter().map(borrowed).collect(),
    };
    let (pairs, energies): (Vec<PairStateTangent>, Vec<f64>) = (0..stage.pairs.len())
        .into_par_iter()
        .map(|p| pass.pair(p))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .unzip();
    let sum = |strong: bool| -> f64 {
        let kept = energies.iter().zip(&frozen.strong);
        kept.filter(|&(_, &s)| s == strong).map(|(e, _)| e).sum()
    };

    let (equations, paos_v) = (&stage.equations, inputs_v.mp2.paos());
    let bases = &equations.bases;
    let singles = pairs.iter().filter_map(|s| s.spaces.single.as_ref());
    let orbitals = OrbitalsAdjoint {
        pair: pairs.iter().map(|s| s.spaces.pair.q.clone()).collect(),
        single: singles.map(|s| s.q.clone()).collect(),
    };
    let overlaps = overlaps_tangent(bases, &inputs.paos, &orbitals, paos_v);

    let source = Source {
        metric: &inputs.metric,
        slabs: &inputs.slabs,
        like,
    };
    let slabs_v = inputs_v.slabs(inputs);
    let source_v = inputs_v.source(&slabs_v);
    let blocks = (&bases.pair, &orbitals.pair, &equations.pairs)
        .into_par_iter()
        .map(|(space, q_v, (blocks, _))| blocks_tangent(&source, &source_v, space, q_v, blocks))
        .collect();
    let (single_blocks, slabs) = (&bases.single, &orbitals.single, &equations.singles)
        .into_par_iter()
        .enumerate()
        .map(|(i, (space, q_v, (blocks, _)))| {
            (
                blocks_tangent(&source, &source_v, space, q_v, blocks),
                slab_tangent(&source, &source_v, i, space, q_v),
            )
        })
        .unzip();
    let weak_exchange = pairs.iter().zip(&frozen.strong);
    let weak_exchange = weak_exchange
        .map(|(state, &strong)| {
            if strong {
                Vec::new()
            } else {
                state.spaces.pair.pnos.exchange.clone()
            }
        })
        .collect();
    Ok(PairStageTangent {
        e_weak: sum(false),
        delta_e_pno: sum(true),
        pairs,
        orbitals,
        overlaps,
        blocks,
        single_blocks,
        lmo_fock: inputs_v.mp2.fock.clone(),
        slabs,
        weak_exchange,
    })
}

/// What every pair's step reads.
struct Pass<'a> {
    frozen: &'a Frozen,
    inputs: &'a PairInputs,
    stage: &'a PairStage,
    inputs_v: &'a mp2::PairInputsTangent,
    slabs: Vec<local_fit::Slab<'a>>,
}

impl Pass<'_> {
    /// Pair `p` up to its spaces, and its energy's derivative: `E_weak`'s
    /// share if it is weak, `ΔE_PNO`'s if it is strong.
    fn pair(&self, p: usize) -> Result<(PairStateTangent, f64)> {
        let (inputs, inputs_v) = (self.inputs, self.inputs_v);
        let (state, domains) = (&self.stage.pairs[p], &self.frozen.mp2.domains);
        let (domain, pair @ [i, j]) = (&state.domain, domains.pairs[p]);
        let n = self.frozen.mp2.n_lmo();
        let of_ends = |fock: &[f64]| [i, j].map(|k| fock[k + k * n]);
        let [f_ii, f_jj] = of_ends(&inputs.fock);
        let at = Point {
            input: Input {
                pair,
                exchange: &state.exchange,
                energies: &domain.energies,
                f_ii,
                f_jj,
            },
            transform: &domain.transform,
            fitted: &state.fitted,
        };

        let domain_v = domain_tangent(&inputs.paos, domain, inputs_v.paos())?;
        let fit = PairFit::new(
            pair,
            &self.slabs,
            &domain.paos,
            domains.pair_aux.row(p),
            &inputs.metric,
        )?;
        let fitted = fit.exchange_block_tangent(&inputs_v.slabs, &inputs_v.metric);
        let input = input_tangent(&at, &domain_v, &fitted, of_ends(&inputs_v.fock));
        let at_v = PointTangent {
            input: &input,
            transform: &domain_v.transform,
            fitted: &fitted,
        };
        let pnos = &state.pno.pnos;
        let single = (i == j).then(|| &self.stage.singles[i]);
        let spaces = pair_tangent(&at, &at_v, pnos, single)?;
        let energy = if self.frozen.strong[p] {
            correction_tangent(&at.input, &input, pnos, &spaces.pair.pnos)
        } else {
            pao_energy_along(&at.input, &input)
        };
        let tangent = PairStateTangent {
            domain: domain_v,
            fit,
            fitted,
            input,
            spaces,
        };
        Ok((tangent, energy))
    }
}

/// `ε_ij[PAO]^v`, the partials of `ccsd_gradient::pno::pao_energy` along
/// `input_v`.
fn pao_energy_along(input: &Input<'_>, input_v: &PnoInputTangent) -> f64 {
    let mut bar = InputAdjoint::zeros(input.energies.len());
    pao_energy(input, &mut bar);
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
    dot(&bar.exchange, &input_v.exchange)
        + dot(&bar.fock, &input_v.fock)
        + bar.f_ii * input_v.f_ii
        + bar.f_jj * input_v.f_jj
}

/// A slab as the local fit takes it.
fn borrowed(slab: &Slab) -> local_fit::Slab<'_> {
    local_fit::Slab {
        values: &slab.values,
        paos: &slab.paos,
        aux: &slab.aux,
    }
}
