//! The whole residual to first order, both ways (#6590; `../README.md`, "The
//! CCSD Hessian", "The residual to first order, both ways"): the terms'
//! tangents put together as `fb_dlpno_ccsd_gradient::residual` puts the
//! terms.
//!
//! - [`Point`], the equations at one t with all that no direction changes;
//!   [`Point::residual_tangent`], `R^v` in t and every input. With no input
//!   moving it is `J x`, what the first-order amplitudes' solve iterates.
//! - [`Reverse`], the point at one λ besides, `Jᵀ λ` and every adjoint
//!   there; [`Reverse::transpose_tangent`] and [`Reverse::adjoint_tangent`],
//!   the tangents of `Point::transpose` and `Point::adjoint` there along an
//!   [`Along`] and `λ^v`.
//!
//! The inputs' tangents are an [`InputsTangent`]. `notes/residual.md` is the
//! account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_ccsd::dress::{FockBlocks, coulomb, dress, fitted_coulomb};
use fb_dlpno_ccsd::energy::{Amplitudes, Equations};
use fb_dlpno_ccsd::linalg::{add, matmul, solve_lower};
use fb_dlpno_ccsd::pno_integrals::{Bases, PairBlocks};
use fb_dlpno_ccsd::{r1, r2_fock, r2_ring};
use fb_dlpno_ccsd_gradient::adjoint::{
    AmplitudesAdjoint, BlocksAdjoint, FockAdjoint, SpacesAdjoint,
};
use fb_dlpno_ccsd_gradient::dress::fitted_coulomb_adjoint;
use fb_dlpno_ccsd_gradient::fock::{Couplings, CouplingsAdjoint, PairOut, hole_fock_adjoint};
use fb_dlpno_ccsd_gradient::residual::{ResidualAdjoint, Set};
use fb_dlpno_ccsd_gradient::ring::{RingAdjoint, RingPoint};
use rayon::prelude::*;

use crate::blocks::fitted_coulomb_tangent;
use crate::dress::{
    coulomb_adjoint_tangent, coulomb_tangent, dress_adjoint_tangent, dress_tangent,
};
use crate::fock::{self, CouplingsTangent, fock_term_adjoint_tangent, fock_term_tangent};
use crate::own_terms::{
    exchange_part_adjoint_tangent, exchange_part_tangent, ladder_adjoint_tangent, ladder_tangent,
};
use crate::ring::{self, RingDirection, ring_term_tangent};
use crate::ring_adjoint::{self, ring_term_adjoint_tangent};
use crate::singles::{self, singles_residual_adjoint_tangent, singles_residual_tangent};
use crate::spaces::{Moving, MovingBases};

/// The tangents of everything the residual reads but the amplitudes.
#[derive(Clone, Copy, Debug)]
pub struct InputsTangent<'a> {
    /// Per pair, `blocks::blocks_tangent`'s: its `metric` is `L^v`.
    pub pairs: &'a [PairBlocks],
    /// Per LMO, its second set's.
    pub singles: &'a [PairBlocks],
    /// The overlaps', and every space's whole Fock block's:
    /// `spaces::overlaps_tangent`'s.
    pub spaces: &'a SpacesAdjoint,
    /// `F_ij^v`, `n_lmo × n_lmo`.
    pub lmo_fock: &'a [f64],
    /// Per LMO, of `Equations::slabs`' values.
    pub slabs: &'a [Vec<f64>],
}

/// One fitted set at the point.
#[derive(Debug)]
struct AtSet {
    /// The singles in the set's space.
    singles: Vec<f64>,
    dressed: (PairBlocks, FockBlocks),
}

/// The equations at one t, with what the residual makes on the way: the
/// parts every coupling reads, as `fb_dlpno_ccsd_gradient::residual::Point`
/// keeps them, and every set dressed. Any t will do.
#[derive(Debug)]
pub struct Point<'a> {
    pub(crate) equations: &'a Equations,
    pub(crate) t: &'a Amplitudes,
    /// `X_K = Σ_mc t_m^c (m c|K)`.
    x: Vec<f64>,
    /// The pairs' sets, then the LMOs'.
    sets: Vec<AtSet>,
    fock: Vec<r2_fock::FockParts>,
    hole_fock: Vec<f64>,
    ring: Vec<r2_ring::RingParts>,
    singles: Vec<Vec<f64>>,
}

/// A direction in the amplitudes and the inputs, with the tangent of the
/// residual's first pass along it: what every coupling's tangent reads,
/// either way. [`Point::along`] makes it.
#[derive(Debug)]
pub struct Along<'a> {
    pub(crate) t: &'a Amplitudes,
    pub(crate) inputs: Option<InputsTangent<'a>>,
    /// `X^v`.
    x: Vec<f64>,
    fock: Vec<r2_fock::FockParts>,
    hole_fock: Vec<f64>,
    ring: Vec<r2_ring::RingParts>,
    singles: Vec<Vec<f64>>,
}

/// One fitted set's tangents along an [`Along`].
struct Moved {
    /// `j^v` in `coulomb`.
    undressed: BlocksAdjoint,
    singles: Vec<f64>,
    dressed: (BlocksAdjoint, FockAdjoint),
}

/// The adjoints that the couplings leave: every pair's parts', the doubles'
/// and, if asked, the overlaps'.
#[derive(Debug)]
struct Couple {
    fock: CouplingsAdjoint,
    ring: RingAdjoint,
    singles: Vec<Vec<f64>>,
    t2: Vec<Vec<f64>>,
    spaces: Option<SpacesAdjoint>,
}

/// One set's adjoints: the dressed blocks', its singles' and the undressed
/// blocks', `j̄` in the last's `coulomb`.
#[derive(Debug)]
struct SetBars {
    blocks: BlocksAdjoint,
    fock: FockAdjoint,
    singles: Vec<f64>,
    undressed: BlocksAdjoint,
}

/// One reverse pass's adjoints that the next order multiplies.
#[derive(Debug)]
struct Bars {
    parts: Couple,
    /// As [`Point::sets`].
    sets: Vec<SetBars>,
    /// `X̄`, whole.
    x: Vec<f64>,
}

/// One task's sums over the sets: the amplitudes, `X̄`, and if everything is
/// asked the spaces' and `F_ij`'s.
struct Undress {
    t: AmplitudesAdjoint,
    x: Vec<f64>,
    rest: Option<(SpacesAdjoint, Vec<f64>)>,
}

/// A [`Point`] at one λ, with the reverse pass there: what the tangents of
/// both reverses multiply, whatever the direction. [`Point::reverse`] makes
/// it.
#[derive(Debug)]
pub struct Reverse<'a> {
    pub(crate) point: &'a Point<'a>,
    lambda: &'a Amplitudes,
    bars: Bars,
    value: ResidualAdjoint,
}

/// The two of `ring`'s reads of a dressed set's tangent, `B̃^v`, in the type
/// it takes them.
fn ring_blocks(blocks: &PairBlocks, v: &BlocksAdjoint) -> PairBlocks {
    PairBlocks {
        pair: blocks.pair,
        ends: blocks.ends,
        occ: blocks.occ.clone(),
        aux: blocks.aux.clone(),
        n: blocks.n,
        metric: Vec::new(),
        ov: v.ov.clone(),
        oo: Vec::new(),
        eo: Vec::new(),
        vv: Vec::new(),
        vo: v.vo.clone(),
    }
}

/// `x += y`, array by array.
fn add_each(x: &mut [Vec<f64>], y: &[Vec<f64>]) {
    for (x, y) in x.iter_mut().zip(y) {
        add(x, 1.0, y);
    }
}

/// A zero of each array's size.
fn zeros(x: &[Vec<f64>]) -> Vec<Vec<f64>> {
    x.iter().map(|x| vec![0.0; x.len()]).collect()
}

impl Couple {
    fn zeros(point: &Point<'_>, whole: bool) -> Couple {
        let bases = &point.equations.bases;
        Couple {
            fock: CouplingsAdjoint::zeros(bases),
            ring: RingAdjoint::zeros(bases),
            singles: zeros(&point.singles),
            t2: zeros(&point.t.t2),
            spaces: whole.then(|| SpacesAdjoint::zeros(bases)),
        }
    }

    fn add(&mut self, other: &Couple) {
        self.fock.add(&other.fock);
        self.ring.add(&other.ring);
        add_each(&mut self.singles, &other.singles);
        add_each(&mut self.t2, &other.t2);
        if let (Some(x), Some(y)) = (&mut self.spaces, &other.spaces) {
            x.add(y);
        }
    }
}

impl SetBars {
    fn zeros(blocks: &PairBlocks) -> SetBars {
        SetBars {
            blocks: BlocksAdjoint::of(blocks),
            fock: FockAdjoint::of(blocks),
            singles: vec![0.0; blocks.n * blocks.occ.len()],
            undressed: BlocksAdjoint::of(blocks),
        }
    }
}

impl Along<'_> {
    fn spaces(&self) -> Option<&SpacesAdjoint> {
        self.inputs.map(|x| x.spaces)
    }

    fn couplings(&self) -> CouplingsTangent<'_> {
        CouplingsTangent {
            parts: &self.fock,
            hole_fock: &self.hole_fock,
            t2: &self.t.t2,
        }
    }

    fn ring(&self) -> RingDirection<'_> {
        RingDirection {
            parts: Some(&self.ring),
            t2: Some(&self.t.t2),
            spaces: self.spaces(),
        }
    }
}

impl<'a> Point<'a> {
    /// Every set of `equations` dressed at `t`, and the residual's first pass
    /// over the pairs.
    #[debug_requires(eq!(t.t1.len(), equations.bases.single.len()), "each LMO has its singles")]
    #[debug_requires(eq!(t.t2.len(), equations.pairs.len()), "each pair has its doubles, a weak one too")]
    #[must_use]
    pub fn new(equations: &'a Equations, t: &'a Amplitudes) -> Point<'a> {
        let mut out = Point {
            equations,
            t,
            x: coulomb(&equations.slabs, &t.t1, equations.naux),
            sets: Vec::new(),
            fock: Vec::new(),
            hole_fock: Vec::new(),
            ring: Vec::new(),
            singles: Vec::new(),
        };
        let dressed = |set: Set| {
            let singles = match set {
                Set::Pair(p) => equations.bases.singles_in_pair(p, &t.t1),
                Set::Single(i) => equations.singles_in_single(i, &t.t1),
            };
            let (blocks, fock) = out.undressed(set);
            AtSet {
                dressed: dress(blocks, fock, &singles, &out.x),
                singles,
            }
        };
        out.sets = out.every_set().into_par_iter().map(dressed).collect();
        let parts: Vec<_> = out.sets[..equations.pairs.len()]
            .par_iter()
            .zip(&t.t2)
            .map(|(set, t)| {
                let (blocks, fock) = &set.dressed;
                let of_ring = r2_ring::parts(blocks);
                let of_singles = r1::parts(blocks, fock, t);
                (r2_fock::parts(blocks, fock, t), (of_ring, of_singles))
            })
            .collect();
        (out.fock, (out.ring, out.singles)) = parts.into_iter().unzip();
        out.hole_fock = r2_fock::hole_fock(&equations.bases, &out.fock);
        out
    }

    /// The first pass's tangent along `t_v`, a weak pair's `t^v` in it, and
    /// `inputs_v`, `None` for inputs at rest.
    #[debug_requires(eq!(t_v.t1.len(), self.t.t1.len()), "each LMO has its singles' tangent")]
    #[debug_requires(eq!(t_v.t2.len(), self.t.t2.len()), "each pair has its doubles' tangent, a weak one too")]
    #[debug_requires(inputs_v.is_none_or(|x| self.agrees(&x)), "every input has its tangent")]
    #[must_use]
    pub fn along<'v>(&self, t_v: &'v Amplitudes, inputs_v: Option<InputsTangent<'v>>) -> Along<'v> {
        self.first_pass(t_v, inputs_v, false).0
    }

    /// `R^v`, the tangent of `Equations::residual` in t along `t_v` and in
    /// every input along `inputs_v`: the residual's shape, a weak pair's
    /// empty. `t_v` has every pair's doubles, zeros for what is at rest, and
    /// without `inputs_v` the result is `J t_v`.
    ///
    /// # Errors
    ///
    /// `Error::unsupported` if the equations' `f_cut` is not zero.
    #[debug_requires(eq!(t_v.t1.len(), self.t.t1.len()), "each LMO has its singles' tangent")]
    #[debug_requires(eq!(t_v.t2.len(), self.t.t2.len()), "each pair has its doubles' tangent, a weak one too")]
    #[debug_requires(inputs_v.is_none_or(|x| self.agrees(&x)), "every input has its tangent")]
    pub fn residual_tangent(
        &self,
        t_v: &Amplitudes,
        inputs_v: Option<InputsTangent<'_>>,
    ) -> Result<Amplitudes> {
        let bases = &self.equations.bases;
        let (along, own) = self.first_pass(t_v, inputs_v, true);
        let moving = (bases, along.spaces());
        let (fock, ring) = (self.couplings(), self.ring_point());
        let t2 = own
            .into_par_iter()
            .enumerate()
            .map(|(p, mut r)| {
                if self.equations.strong[p] {
                    let of_fock = fock_term_tangent(moving, p, (&fock, &along.couplings()))?;
                    add(&mut r, 1.0, &of_fock);
                    add(
                        &mut r,
                        1.0,
                        &ring_term_tangent(bases, p, &ring, &along.ring()),
                    );
                }
                Ok(r)
            })
            .collect::<Result<_>>()?;
        let t1 = (0..bases.n_lmo)
            .into_par_iter()
            .map(|i| {
                let (_, f_v) = self.moved(Set::Single(i), &along).dressed;
                // F̃_ai is end 0's.
                let f_vo_v = &f_v.vo[..bases.single[i].len()];
                singles_residual_tangent(moving, i, [&self.singles, &along.singles], f_vo_v)
            })
            .collect();
        Ok(Amplitudes { t1, t2 })
    }

    /// The reverse pass at `lambda`, which has the residual's shape, nothing
    /// read of a weak pair's. Its derivative along λ alone is itself, so it is
    /// made by the tangent's own code.
    ///
    /// # Errors
    ///
    /// As [`Point::residual_tangent`].
    #[debug_requires(eq!(lambda.t1.len(), self.t.t1.len()), "each LMO has its multiplier")]
    #[debug_requires(eq!(lambda.t2.len(), self.t.t2.len()), "each pair has its multiplier")]
    pub fn reverse(&'a self, lambda: &'a Amplitudes) -> Result<Reverse<'a>> {
        let nothing = Amplitudes {
            t1: zeros(&self.t.t1),
            t2: zeros(&self.t.t2),
        };
        let sets = self.every_set();
        let at = Bars {
            parts: Couple::zeros(self, false),
            sets: sets
                .iter()
                .map(|&set| SetBars::zeros(&self.undressed(set).0))
                .collect(),
            x: vec![0.0; self.x.len()],
        };
        let (value, parts, x, kept) = self.back(
            &at,
            &self.along(&nothing, None),
            [&nothing, lambda],
            true,
            &Vec::new,
            &|to: &mut Vec<_>, set, bars| to.push((set, bars)),
        )?;
        let mut kept: Vec<(Set, SetBars)> = kept.into_iter().flatten().collect();
        kept.sort_by_key(|x| x.0);
        let sets = kept.into_iter().map(|x| x.1).collect();
        Ok(Reverse {
            point: self,
            lambda,
            bars: Bars { parts, sets, x },
            value,
        })
    }

    /// Whether `inputs_v` is over the equations' pairs and LMOs.
    fn agrees(&self, inputs_v: &InputsTangent<'_>) -> bool {
        let (n_lmo, pairs) = (self.equations.singles.len(), self.equations.pairs.len());
        [inputs_v.pairs.len(), inputs_v.spaces.pair_fock.len()] == [pairs; 2]
            && [inputs_v.singles.len(), inputs_v.slabs.len()] == [n_lmo; 2]
            && inputs_v.lmo_fock.len() == n_lmo * n_lmo
    }

    /// The pairs' sets, then the LMOs'.
    fn every_set(&self) -> Vec<Set> {
        let pairs = (0..self.equations.pairs.len()).map(Set::Pair);
        let singles = (0..self.equations.singles.len()).map(Set::Single);
        pairs.chain(singles).collect()
    }

    fn undressed(&self, set: Set) -> &'a (PairBlocks, FockBlocks) {
        match set {
            Set::Pair(p) => &self.equations.pairs[p],
            Set::Single(i) => &self.equations.singles[i],
        }
    }

    /// Where a set is among [`Point::sets`].
    fn place(&self, set: Set) -> usize {
        match set {
            Set::Pair(p) => p,
            Set::Single(i) => self.equations.pairs.len() + i,
        }
    }

    fn couplings(&self) -> Couplings<'_> {
        Couplings {
            parts: &self.fock,
            hole_fock: &self.hole_fock,
            t2: &self.t.t2,
            f_cut: self.equations.f_cut,
        }
    }

    fn ring_point(&self) -> RingPoint<'_> {
        RingPoint {
            parts: &self.ring,
            t2: &self.t.t2,
        }
    }

    /// [`Point::along`], and with `own` asked each strong pair's terms of its
    /// own blocks beside it, which only `R^v` reads; empty for a weak one.
    fn first_pass<'v>(
        &self,
        t_v: &'v Amplitudes,
        inputs_v: Option<InputsTangent<'v>>,
        own: bool,
    ) -> (Along<'v>, Vec<Vec<f64>>) {
        let equations = self.equations;
        let slabs = (&equations.slabs[..], inputs_v.map(|x| x.slabs));
        let mut out = Along {
            t: t_v,
            inputs: inputs_v,
            x: coulomb_tangent(slabs, [&self.t.t1, &t_v.t1], equations.naux),
            fock: Vec::new(),
            hole_fock: Vec::new(),
            ring: Vec::new(),
            singles: Vec::new(),
        };
        let bases = (&equations.bases, out.spaces());
        let parts: Vec<_> = (0..equations.pairs.len())
            .into_par_iter()
            .map(|p| {
                let (at, fock) = &self.sets[p].dressed;
                let (at_v, fock_v) = &self.moved(Set::Pair(p), &out).dressed;
                let blocks = (at, at_v);
                let t = [&self.t.t2[p][..], &t_v.t2[p]];
                let mut of_own = Vec::new();
                if own && equations.strong[p] {
                    of_own = ladder_tangent(blocks, t);
                    let t2 = [&self.t.t2[..], &t_v.t2];
                    add(
                        &mut of_own,
                        1.0,
                        &exchange_part_tangent(bases, p, blocks, t2),
                    );
                }
                let of_ring = ring::parts_tangent(at, &ring_blocks(at, at_v));
                let of_singles = singles::parts_tangent(blocks, (fock, fock_v), t);
                let of_fock = fock::parts_tangent(blocks, fock_v, t);
                ((of_fock, of_ring), (of_singles, of_own))
            })
            .collect();
        let own;
        ((out.fock, out.ring), (out.singles, own)) = parts.into_iter().unzip();
        // Linear in the parts.
        out.hole_fock = r2_fock::hole_fock(&equations.bases, &out.fock);
        (out, own)
    }

    /// One set's tangents.
    fn moved(&self, set: Set, along: &Along<'_>) -> Moved {
        let equations = self.equations;
        let (blocks, _) = self.undressed(set);
        let at = &self.sets[self.place(set)];
        let bases = MovingBases {
            bases: &equations.bases,
            spaces_v: along.spaces(),
        };
        let (t1, t1_v) = (&self.t.t1, Some(&along.t.t1[..]));
        let (singles, space, inputs) = match set {
            Set::Pair(p) => (
                bases.singles_in_pair(p, t1, t1_v),
                &equations.bases.pair[p],
                along
                    .inputs
                    .map(|x| (&x.pairs[p], &x.spaces.pair_fock[p], x)),
            ),
            Set::Single(i) => (
                bases.singles_in_single(equations, i, t1, t1_v),
                &equations.bases.single[i],
                along
                    .inputs
                    .map(|x| (&x.singles[i], &x.spaces.single_fock[i], x)),
            ),
        };
        let singles = singles.v.expect("the singles' tangent is given");
        let mut fock_v = FockAdjoint::of(blocks);
        let undressed = if let Some((blocks_v, f_v, inputs)) = inputs {
            fock_v.oo = FockBlocks::scf(blocks, space, inputs.lmo_fock).oo;
            fock_v.vv.clone_from(f_v);
            BlocksAdjoint {
                ov: blocks_v.ov.clone(),
                oo: blocks_v.oo.clone(),
                eo: blocks_v.eo.clone(),
                vv: blocks_v.vv.clone(),
                vo: blocks_v.vo.clone(),
                coulomb: fitted_coulomb_tangent(blocks, blocks_v, &self.x, &along.x),
            }
        } else {
            BlocksAdjoint {
                coulomb: fitted_coulomb(blocks, &along.x),
                ..BlocksAdjoint::of(blocks)
            }
        };
        let dressed = dress_tangent(
            (blocks, &undressed),
            &at.dressed,
            &fock_v,
            [&at.singles, &singles],
            &self.x,
        );
        Moved {
            undressed,
            singles,
            dressed,
        }
    }

    /// The tangent of the whole reverse pass at `lambda`, λ and `λ^v`, whose
    /// own adjoints are `at`: everything it returns, sums and hands to `sink`
    /// is a tangent. Without `whole` the inputs' are not formed. The passes
    /// and tasks are `fb_dlpno_ccsd_gradient::residual`'s.
    fn back<S: Send>(
        &self,
        at: &Bars,
        along: &Along<'_>,
        lambda: [&Amplitudes; 2],
        whole: bool,
        state: &(impl Fn() -> S + Sync),
        sink: &(impl Fn(&mut S, Set, SetBars) + Sync),
    ) -> Result<(ResidualAdjoint, Couple, Vec<f64>, Vec<S>)> {
        let equations = self.equations;
        let sets = self.every_set();
        let tasks = rayon::current_num_threads().clamp(1, sets.len().max(1));

        // The couplings, onto every pair's parts.
        let couples: Vec<Couple> = (0..tasks)
            .into_par_iter()
            .map(|first| {
                let mut out = Couple::zeros(self, whole);
                for &set in sets.iter().skip(first).step_by(tasks) {
                    self.uncouple(set, along, lambda, &mut out)?;
                }
                Ok(out)
            })
            .collect::<Result<_>>()?;
        let mut couples = couples.into_iter();
        let mut parts = couples.next().expect("there is a task");
        couples.for_each(|other| parts.add(&other));
        // Linear in what it moves.
        hole_fock_adjoint(&equations.bases, &mut parts.fock);

        // A set at a time through its dressing.
        let n_lmo = equations.bases.n_lmo;
        let shares: Vec<(Undress, S)> = (0..tasks)
            .into_par_iter()
            .map(|first| {
                let mut state = state();
                let mut out = Undress {
                    t: AmplitudesAdjoint::zeros(&equations.bases),
                    x: vec![0.0; equations.naux],
                    rest: whole.then(|| {
                        let spaces = SpacesAdjoint::zeros(&equations.bases);
                        (spaces, vec![0.0; n_lmo * n_lmo])
                    }),
                };
                for &set in sets.iter().skip(first).step_by(tasks) {
                    let bars = self.undress(set, at, along, lambda, &parts, &mut out);
                    sink(&mut state, set, bars);
                }
                (out, state)
            })
            .collect();

        let slabs = equations.slabs.iter().map(|s| vec![0.0; s.values.len()]);
        let mut out = ResidualAdjoint {
            amplitudes: AmplitudesAdjoint::zeros(&equations.bases),
            spaces: SpacesAdjoint::zeros(&equations.bases),
            lmo_fock: vec![0.0; n_lmo * n_lmo],
            slabs: slabs.collect(),
        };
        add_each(&mut out.amplitudes.t2, &parts.t2);
        if let Some(spaces) = &parts.spaces {
            out.spaces.add(spaces);
        }
        let mut x_bar = vec![0.0; equations.naux];
        let mut states = Vec::with_capacity(tasks);
        for (share, state) in shares {
            out.amplitudes.add(&share.t);
            add(&mut x_bar, 1.0, &share.x);
            if let Some((spaces, fock)) = &share.rest {
                out.spaces.add(spaces);
                add(&mut out.lmo_fock, 1.0, fock);
            }
            states.push(state);
        }
        // Every set's X̄ is in.
        coulomb_adjoint_tangent(
            (&equations.slabs, along.inputs.map(|x| x.slabs)),
            [&self.t.t1, &along.t.t1],
            [&at.x, &x_bar],
            &mut out.amplitudes.t1,
            whole.then_some(&mut out.slabs),
        );
        Ok((out, parts, x_bar, states))
    }

    /// The coupling terms of a strong pair, or the singles residual of an
    /// LMO, onto `out`.
    fn uncouple(
        &self,
        set: Set,
        along: &Along<'_>,
        lambda: [&Amplitudes; 2],
        out: &mut Couple,
    ) -> Result<()> {
        let bases = &self.equations.bases;
        let moving = (bases, along.spaces());
        match set {
            Set::Pair(p) if self.equations.strong[p] => {
                let r_bar = lambda.map(|x| &x.t2[p][..]);
                fock_term_adjoint_tangent(
                    moving,
                    p,
                    (&self.couplings(), &along.couplings()),
                    r_bar,
                    &mut out.fock,
                    &mut out.t2,
                    out.spaces.as_mut(),
                )?;
                ring_term_adjoint_tangent(
                    bases,
                    p,
                    &self.ring_point(),
                    &along.ring(),
                    &Moving::new(r_bar[0], Some(r_bar[1])),
                    &mut out.ring,
                    &mut out.t2,
                    out.spaces.as_mut(),
                );
            }
            Set::Pair(_) => {}
            Set::Single(i) => {
                let r_bar = lambda.map(|x| &x.t1[i][..]);
                singles_residual_adjoint_tangent(
                    moving,
                    i,
                    [&self.singles, &along.singles],
                    r_bar,
                    &mut out.singles,
                    // F̃̄_ai^v is λ_i^v, which `undress` puts in.
                    &mut vec![0.0; r_bar[0].len()],
                    out.spaces.as_mut(),
                );
            }
        }
        Ok(())
    }

    /// One set: from its parts' adjoints, or an LMO's λ_i, to its dressed
    /// blocks', and those through the dressing. The undressed blocks' are
    /// zeros if `out` has no `rest`.
    fn undress(
        &self,
        set: Set,
        at: &Bars,
        along: &Along<'_>,
        lambda: [&Amplitudes; 2],
        parts: &Couple,
        out: &mut Undress,
    ) -> SetBars {
        let equations = self.equations;
        let undressed = &self.undressed(set).0;
        let AtSet { singles, dressed } = &self.sets[self.place(set)];
        let bars = &at.sets[self.place(set)];
        let moved = self.moved(set, along);
        let with_ov = out.rest.is_some();

        let mut b_bar = BlocksAdjoint::of(undressed);
        let mut f_bar = FockAdjoint::of(undressed);
        match set {
            Set::Pair(p) => {
                let blocks = (&dressed.0, &moved.dressed.0);
                let fock = (&dressed.1, &moved.dressed.1);
                let t = [&self.t.t2[p][..], &along.t.t2[p]];
                let mut t_bar = vec![0.0; t[0].len()];
                let bar = [&at.parts.fock.parts[p], &parts.fock.parts[p]];
                let to = PairOut {
                    blocks: &mut b_bar,
                    fock: &mut f_bar,
                    t: &mut t_bar,
                    with_ov,
                };
                fock::parts_adjoint_tangent(blocks, t, bar, to);
                let bar = [&at.parts.singles[p][..], &parts.singles[p]];
                let to = PairOut {
                    blocks: &mut b_bar,
                    fock: &mut f_bar,
                    t: &mut t_bar,
                    with_ov,
                };
                singles::parts_adjoint_tangent(blocks, fock, t, bar, to);
                ring_adjoint::parts_adjoint_tangent(
                    blocks.0,
                    &ring_blocks(blocks.0, blocks.1),
                    [&at.parts.ring.parts[p], &parts.ring.parts[p]],
                    &mut b_bar,
                    with_ov,
                );
                if equations.strong[p] {
                    let r_bar = lambda.map(|x| &x.t2[p][..]);
                    let back = ladder_adjoint_tangent(blocks, t, r_bar, Some(&mut b_bar));
                    add(&mut t_bar, 1.0, &back);
                    let spaces = out.rest.as_mut().map(|(spaces, _)| spaces);
                    exchange_part_adjoint_tangent(
                        (&equations.bases, along.spaces()),
                        p,
                        blocks,
                        [&self.t.t2, &along.t.t2],
                        r_bar,
                        &mut out.t.t2,
                        Some((&mut b_bar, spaces)),
                    );
                }
                add(&mut out.t.t2[p], 1.0, &t_bar);
            }
            // F̃_ai is end 0's.
            Set::Single(i) => f_bar.vo[..undressed.n].copy_from_slice(&lambda[1].t1[i]),
        }

        let mut to = with_ov.then(|| (BlocksAdjoint::of(undressed), FockAdjoint::of(undressed)));
        let (t_bar, j_bar) = dress_adjoint_tangent(
            (undressed, &moved.undressed),
            (dressed, &moved.dressed),
            [singles, &moved.singles],
            &self.x,
            [bars.blocks.clone(), b_bar.clone()],
            [bars.fock.clone(), f_bar.clone()],
            to.as_mut(),
        );
        self.unfit_coulomb(set, along, [&bars.undressed.coulomb, &j_bar], &mut out.x);
        self.uncarry(set, along, &Moving::new(&bars.singles, Some(&t_bar)), out);
        let undressed = to.map_or_else(
            || BlocksAdjoint::of(undressed),
            |(b, f)| {
                self.keep_fock(set, &f, out);
                b
            },
        );
        SetBars {
            blocks: b_bar,
            fock: f_bar,
            singles: t_bar,
            undressed,
        }
    }

    /// `X̄_K^v += 2 (L⁻ᵀ j̄)_K^v`, `(L⁻ᵀ j̄)^v = L⁻ᵀ (j̄^v − L^vᵀ L⁻ᵀ j̄)`.
    fn unfit_coulomb(&self, set: Set, along: &Along<'_>, j_bar: [&[f64]; 2], x_bar: &mut [f64]) {
        let blocks = &self.undressed(set).0;
        let nk = blocks.naux();
        let mut j_bar_v = j_bar[1].to_vec();
        if let Some(inputs) = along.inputs {
            let blocks_v = match set {
                Set::Pair(p) => &inputs.pairs[p],
                Set::Single(i) => &inputs.singles[i],
            };
            let mut back = j_bar[0].to_vec();
            solve_lower(&blocks.metric, nk, true, &mut back);
            let of_l = matmul(&blocks_v.metric, (nk, nk), true, &back, (nk, 1), false);
            add(&mut j_bar_v, -1.0, &of_l);
        }
        fitted_coulomb_adjoint(blocks, &j_bar_v, x_bar);
    }

    /// A set's singles' adjoint back through the carries.
    fn uncarry(&self, set: Set, along: &Along<'_>, t_bar: &Moving, out: &mut Undress) {
        let bases = MovingBases {
            bases: &self.equations.bases,
            spaces_v: along.spaces(),
        };
        let (t1, t1_v) = (&self.t.t1, Some(&along.t.t1[..]));
        let to = &mut out.t.t1;
        let spaces = out.rest.as_mut().map(|(spaces, _)| spaces);
        match set {
            Set::Pair(p) => bases.singles_in_pair_adjoint(p, t1, t1_v, t_bar, to, spaces),
            Set::Single(i) => {
                bases.singles_in_single_adjoint(self.equations, i, t1, t1_v, t_bar, to, spaces);
            }
        }
    }

    /// An undressed set's `f̄` onto its space's and `F_ij`'s.
    fn keep_fock(&self, set: Set, f_bar: &FockAdjoint, out: &mut Undress) {
        let bases: &Bases = &self.equations.bases;
        let blocks = &self.undressed(set).0;
        let Some((spaces, lmo_fock)) = &mut out.rest else {
            return;
        };
        let f = match set {
            Set::Pair(p) => &mut spaces.pair_fock[p],
            Set::Single(i) => &mut spaces.single_fock[i],
        };
        add(f, 1.0, &f_bar.vv);
        let ends = f_bar.oo.chunks_exact(blocks.occ.len());
        for (&e, bar) in blocks.pair.iter().zip(ends) {
            for (&k, bar) in blocks.occ.iter().zip(bar) {
                lmo_fock[k + bases.n_lmo * e] += bar;
            }
        }
    }
}

impl Reverse<'_> {
    /// `Point::adjoint`'s result at λ: what `spaces::orbitals_adjoint_tangent`
    /// takes beside the tangents.
    #[must_use]
    pub fn value(&self) -> &ResidualAdjoint {
        &self.value
    }

    /// `(Jᵀ λ)^v`, the tangent of `Point::transpose`, along `along` and
    /// `lambda_v`: with `None` for the latter, `(Jᵀ)^v λ`, the first-order
    /// multipliers' source. A diagonal pair's is as it falls: only its
    /// symmetric part has a meaning.
    ///
    /// # Errors
    ///
    /// `Error::unsupported` if the equations' `f_cut` is not zero.
    #[debug_requires(lambda_v.is_none_or(|x| eq!(x.t1.len(), self.lambda.t1.len())), "each LMO has its multiplier's tangent")]
    #[debug_requires(lambda_v.is_none_or(|x| eq!(x.t2.len(), self.lambda.t2.len())), "each pair has its multiplier's tangent")]
    pub fn transpose_tangent(
        &self,
        along: &Along<'_>,
        lambda_v: Option<&Amplitudes>,
    ) -> Result<AmplitudesAdjoint> {
        let (out, ..) = self.back(along, lambda_v, false, &|| (), &|(), _, _| ())?;
        Ok(out.amplitudes)
    }

    /// The tangent of `Point::adjoint` along `along` and `lambda_v`, `None`
    /// for λ at rest.
    ///
    /// Each undressed set's goes to `sink` as there: `[B̄, B̄^v]`, `[j̄, j̄^v]`
    /// in their `coulomb`, and `[X, X^v]`, what `blocks::blocks_adjoint_tangent`
    /// takes beside the source and the space. The states, the tasks and their
    /// order are `Point::adjoint`'s.
    ///
    /// # Errors
    ///
    /// As [`Reverse::transpose_tangent`].
    #[debug_requires(lambda_v.is_none_or(|x| eq!(x.t1.len(), self.lambda.t1.len())), "each LMO has its multiplier's tangent")]
    #[debug_requires(lambda_v.is_none_or(|x| eq!(x.t2.len(), self.lambda.t2.len())), "each pair has its multiplier's tangent")]
    pub fn adjoint_tangent<S: Send>(
        &self,
        along: &Along<'_>,
        lambda_v: Option<&Amplitudes>,
        state: impl Fn() -> S + Sync,
        sink: impl Fn(&mut S, Set, [BlocksAdjoint; 2], [&[f64]; 2]) + Sync,
    ) -> Result<(ResidualAdjoint, Vec<S>)> {
        let hand = |state: &mut S, set: Set, bars_v: SetBars| {
            let at = &self.bars.sets[self.point.place(set)].undressed;
            let x = [&self.point.x[..], &along.x];
            sink(state, set, [at.clone(), bars_v.undressed], x);
        };
        let (out, _, _, states) = self.back(along, lambda_v, true, &state, &hand)?;
        Ok((out, states))
    }

    fn back<S: Send>(
        &self,
        along: &Along<'_>,
        lambda_v: Option<&Amplitudes>,
        whole: bool,
        state: &(impl Fn() -> S + Sync),
        sink: &(impl Fn(&mut S, Set, SetBars) + Sync),
    ) -> Result<(ResidualAdjoint, Couple, Vec<f64>, Vec<S>)> {
        let at_rest;
        let lambda_v = if let Some(lambda_v) = lambda_v {
            lambda_v
        } else {
            at_rest = Amplitudes {
                t1: zeros(&self.lambda.t1),
                t2: zeros(&self.lambda.t2),
            };
            &at_rest
        };
        let lambda = [self.lambda, lambda_v];
        self.point
            .back(&self.bars, along, lambda, whole, state, sink)
    }
}
