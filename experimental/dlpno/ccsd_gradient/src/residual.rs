//! The whole residual backwards (#6221; `../README.md`, "The CCSD
//! gradient", "The residual backwards"): `Equations::residual`'s two passes
//! over the pairs in the opposite order.
//!
//! - [`Point`], the forward's first pass at one t, kept: what both reverse
//!   passes read, whatever the multipliers.
//! - [`Point::transpose`], `Jᵀ λ`, `J = ∂R/∂t`: what the Λ iterations apply.
//! - [`Point::adjoint`], the same and every other input's adjoint: the
//!   overlaps', the Fock blocks', `F_ij`'s, the singles' slabs', and each
//!   undressed set's, handed to the caller's sink as it is made.
//!
//! `notes/residual.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_ccsd::dress::{FockBlocks, coulomb, dress};
use fb_dlpno_ccsd::energy::{Amplitudes, Equations};
use fb_dlpno_ccsd::linalg::add;
use fb_dlpno_ccsd::pno_integrals::PairBlocks;
use fb_dlpno_ccsd::{r1, r2_fock, r2_ring};
use rayon::prelude::*;

use crate::adjoint::{AmplitudesAdjoint, BlocksAdjoint, FockAdjoint, SpacesAdjoint};
use crate::dress::{coulomb_adjoint, dress_adjoint, fitted_coulomb_adjoint};
use crate::fock::{self, Couplings, CouplingsAdjoint, PairOut, fock_term_adjoint};
use crate::own_terms::{exchange_part_adjoint, ladder_adjoint};
use crate::ring::{self, RingAdjoint, RingPoint, ring_term_adjoint};
use crate::singles::{self, singles_residual_adjoint};
use crate::spaces::{singles_in_pair_adjoint, singles_in_single_adjoint};

/// One of the residual's fitted sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Set {
    /// `Equations::pairs[p]`, in pair p's PNOs.
    Pair(usize),
    /// `Equations::singles[i]`, the diagonal pair ii's in i's singles space.
    Single(usize),
}

/// The amplitudes a residual is differentiated at, with what its first pass
/// makes of them: the parts every coupling reads, and no dressed set.
#[derive(Debug)]
pub struct Point<'a> {
    equations: &'a Equations,
    t: &'a Amplitudes,
    /// `X_K = Σ_mc t_m^c (m c|K)`, over the whole fitting set.
    x: Vec<f64>,
    fock: Vec<r2_fock::FockParts>,
    hole_fock: Vec<f64>,
    ring: Vec<r2_ring::RingParts>,
    singles: Vec<Vec<f64>>,
}

/// What [`Point::adjoint`] returns: the adjoint of `⟨λ, R⟩` in everything the
/// residual reads but the undressed sets, which went to the sink.
#[derive(Clone, Debug, PartialEq)]
pub struct ResidualAdjoint {
    /// `Jᵀ λ`, a weak pair's `t̄` among the doubles.
    pub amplitudes: AmplitudesAdjoint,
    /// Of the overlaps, and of every space's whole Fock block, a pair's and
    /// a second set's.
    pub spaces: SpacesAdjoint,
    /// Of `F_ij` at `i + n_lmo j`, from every set's `F_ke`; not symmetric.
    pub lmo_fock: Vec<f64>,
    /// Of `Equations::slabs`' values, per LMO: the Coulomb vector's use of
    /// them, no fit.
    pub slabs: Vec<Vec<f64>>,
}

impl ResidualAdjoint {
    fn zeros(equations: &Equations) -> ResidualAdjoint {
        let slabs = equations.slabs.iter().map(|s| vec![0.0; s.values.len()]);
        ResidualAdjoint {
            amplitudes: AmplitudesAdjoint::zeros(&equations.bases),
            spaces: SpacesAdjoint::zeros(&equations.bases),
            lmo_fock: vec![0.0; equations.bases.n_lmo.pow(2)],
            slabs: slabs.collect(),
        }
    }
}

/// One task's sums of the first reverse pass: every pair's parts and the
/// doubles.
struct Couple {
    fock: CouplingsAdjoint,
    ring: RingAdjoint,
    singles: Vec<Vec<f64>>,
    t2: Vec<Vec<f64>>,
    spaces: Option<SpacesAdjoint>,
}

/// One task's sums of the second: the amplitudes, `X̄`, and with everything
/// asked the spaces' and `F_ij`'s adjoints.
struct Undress {
    t: AmplitudesAdjoint,
    x: Vec<f64>,
    rest: Option<(SpacesAdjoint, Vec<f64>)>,
}

/// One set as the second pass meets it.
struct Dressed<'a> {
    undressed: &'a (PairBlocks, FockBlocks),
    dressed: (PairBlocks, FockBlocks),
    /// The singles in the set's space.
    singles: Vec<f64>,
}

impl<'a> Point<'a> {
    /// The residual's first pass at `t`: every pair dressed once.
    #[debug_requires(eq!(t.t1.len(), equations.bases.single.len()), "each LMO has its singles")]
    #[debug_requires(eq!(t.t2.len(), equations.pairs.len()), "each pair has its doubles, a weak one too")]
    #[must_use]
    pub fn new(equations: &'a Equations, t: &'a Amplitudes) -> Point<'a> {
        let mut out = Point {
            equations,
            t,
            x: coulomb(&equations.slabs, &t.t1, equations.naux),
            fock: Vec::new(),
            hole_fock: Vec::new(),
            ring: Vec::new(),
            singles: Vec::new(),
        };
        let parts: Vec<_> = (0..equations.pairs.len())
            .into_par_iter()
            .map(|p| {
                let (blocks, fock) = out.dressed(Set::Pair(p)).dressed;
                let fock_parts = r2_fock::parts(&blocks, &fock, &t.t2[p]);
                let singles = r1::parts(&blocks, &fock, &t.t2[p]);
                (fock_parts, (r2_ring::parts(&blocks), singles))
            })
            .collect();
        (out.fock, (out.ring, out.singles)) = parts.into_iter().unzip();
        out.hole_fock = r2_fock::hole_fock(&equations.bases, &out.fock);
        out
    }

    /// `Jᵀ λ`, the adjoint of `⟨λ, R(t)⟩` in t: [`Point::adjoint`]'s
    /// `amplitudes` to rounding, forming no undressed block's adjoint and no
    /// overlap's. `lambda` has the residual's shape, nothing read of a weak
    /// pair's, which gets a `t̄` all the same.
    ///
    /// A diagonal pair's `t̄_ii` is as it falls: only its symmetric part has
    /// a meaning.
    ///
    /// # Errors
    ///
    /// `Error::unsupported` if the equations' `f_cut` is not zero.
    #[debug_requires(eq!(lambda.t1.len(), self.t.t1.len()), "each LMO has its multiplier")]
    #[debug_requires(eq!(lambda.t2.len(), self.t.t2.len()), "each pair has its multiplier")]
    pub fn transpose(&self, lambda: &Amplitudes) -> Result<AmplitudesAdjoint> {
        let (out, _) = self.back(lambda, false, &|| (), &|(), _, _, _| ())?;
        Ok(out.amplitudes)
    }

    /// The adjoint of `⟨λ, R(t)⟩` in every input of the residual.
    ///
    /// Each undressed set's adjoint, its `coulomb` the fitted vector's, goes
    /// to `sink` with the unfitted `X` that vector was made from, and is
    /// dropped: all of them are never held. `sink` writes on a state that
    /// `state` makes, one a task, and the states are returned in the tasks'
    /// order for the caller to sum. Every pair's set and every LMO's comes
    /// once, a task's in a fixed order, so that a rerun on as many threads is
    /// the same to the bit.
    ///
    /// # Errors
    ///
    /// As [`Point::transpose`].
    #[debug_requires(eq!(lambda.t1.len(), self.t.t1.len()), "each LMO has its multiplier")]
    #[debug_requires(eq!(lambda.t2.len(), self.t.t2.len()), "each pair has its multiplier")]
    pub fn adjoint<S: Send>(
        &self,
        lambda: &Amplitudes,
        state: impl Fn() -> S + Sync,
        sink: impl Fn(&mut S, Set, BlocksAdjoint, &[f64]) + Sync,
    ) -> Result<(ResidualAdjoint, Vec<S>)> {
        self.back(lambda, true, &state, &sink)
    }

    /// One set dressed.
    fn dressed(&self, set: Set) -> Dressed<'a> {
        let (equations, t1) = (self.equations, &self.t.t1);
        let (undressed, singles) = match set {
            Set::Pair(p) => (&equations.pairs[p], equations.bases.singles_in_pair(p, t1)),
            Set::Single(i) => (&equations.singles[i], equations.singles_in_single(i, t1)),
        };
        Dressed {
            undressed,
            dressed: dress(&undressed.0, &undressed.1, &singles, &self.x),
            singles,
        }
    }

    fn back<S: Send>(
        &self,
        lambda: &Amplitudes,
        whole: bool,
        state: &(impl Fn() -> S + Sync),
        sink: &(impl Fn(&mut S, Set, BlocksAdjoint, &[f64]) + Sync),
    ) -> Result<(ResidualAdjoint, Vec<S>)> {
        let equations = self.equations;
        let sets: Vec<Set> = (0..equations.pairs.len())
            .map(Set::Pair)
            .chain((0..equations.singles.len()).map(Set::Single))
            .collect();
        let tasks = rayon::current_num_threads().clamp(1, sets.len().max(1));

        // The second pass of the forward, backwards: onto every pair's parts.
        let couples: Vec<Couple> = (0..tasks)
            .into_par_iter()
            .map(|first| self.couplings(lambda, whole, sets.iter().skip(first).step_by(tasks)))
            .collect::<Result<_>>()?;
        let mut couples = couples.into_iter();
        let mut parts = couples.next().expect("there is a task");
        for other in couples {
            parts.fock.add(&other.fock);
            parts.ring.add(&other.ring);
            for (x, y) in parts.singles.iter_mut().zip(&other.singles) {
                add(x, 1.0, y);
            }
            for (x, y) in parts.t2.iter_mut().zip(&other.t2) {
                add(x, 1.0, y);
            }
            if let (Some(x), Some(y)) = (&mut parts.spaces, &other.spaces) {
                x.add(y);
            }
        }
        fock::hole_fock_adjoint(&equations.bases, &mut parts.fock);

        // The first, backwards: a set at a time through its dressing.
        let shares: Vec<(Undress, S)> = (0..tasks)
            .into_par_iter()
            .map(|first| {
                let mut state = state();
                let mut out = Undress {
                    t: AmplitudesAdjoint::zeros(&equations.bases),
                    x: vec![0.0; equations.naux],
                    rest: whole.then(|| {
                        let fock = vec![0.0; equations.bases.n_lmo.pow(2)];
                        (SpacesAdjoint::zeros(&equations.bases), fock)
                    }),
                };
                for &set in sets.iter().skip(first).step_by(tasks) {
                    let bar = self.undress(set, lambda, &parts, &mut out);
                    if let Some(bar) = bar {
                        sink(&mut state, set, bar, &self.x);
                    }
                }
                (out, state)
            })
            .collect();

        let mut out = ResidualAdjoint::zeros(equations);
        out.amplitudes.t2 = parts.t2;
        if let Some(spaces) = parts.spaces {
            out.spaces = spaces;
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
        coulomb_adjoint(
            &equations.slabs,
            &self.t.t1,
            &x_bar,
            &mut out.amplitudes.t1,
            whole.then_some(&mut out.slabs),
        );
        Ok((out, states))
    }

    /// The coupling terms of the strong pairs, and the singles residuals of
    /// the LMOs, among `sets`.
    fn couplings<'s>(
        &self,
        lambda: &Amplitudes,
        whole: bool,
        sets: impl Iterator<Item = &'s Set>,
    ) -> Result<Couple> {
        let (equations, bases, t2) = (self.equations, &self.equations.bases, &self.t.t2);
        let mut out = Couple {
            fock: CouplingsAdjoint::zeros(bases),
            ring: RingAdjoint::zeros(bases),
            singles: self.singles.iter().map(|x| vec![0.0; x.len()]).collect(),
            t2: t2.iter().map(|x| vec![0.0; x.len()]).collect(),
            spaces: whole.then(|| SpacesAdjoint::zeros(bases)),
        };
        let fock = Couplings {
            parts: &self.fock,
            hole_fock: &self.hole_fock,
            t2,
            f_cut: equations.f_cut,
        };
        let ring = RingPoint {
            parts: &self.ring,
            t2,
        };
        for &set in sets {
            let spaces = out.spaces.as_mut();
            match set {
                Set::Pair(p) if equations.strong[p] => {
                    let bar = &lambda.t2[p];
                    let mut spaces = spaces;
                    let to = spaces.as_deref_mut();
                    fock_term_adjoint(bases, p, &fock, bar, &mut out.fock, &mut out.t2, to)?;
                    ring_term_adjoint(bases, p, &ring, bar, &mut out.ring, &mut out.t2, spaces);
                }
                Set::Pair(_) => {}
                Set::Single(i) => {
                    let bar = &lambda.t1[i];
                    // F̃̄_ai is λ_i, which `undress` puts in.
                    let mut f_vo_bar = vec![0.0; bar.len()];
                    let parts = &mut out.singles;
                    singles_residual_adjoint(
                        bases,
                        i,
                        &self.singles,
                        bar,
                        parts,
                        &mut f_vo_bar,
                        spaces,
                    );
                }
            }
        }
        Ok(out)
    }

    /// One set: from its parts' adjoints, or an LMO's `λ_i`, to its dressed
    /// blocks', and those through the dressing. The undressed blocks' is
    /// returned if `out` has a `rest`.
    fn undress(
        &self,
        set: Set,
        lambda: &Amplitudes,
        parts: &Couple,
        out: &mut Undress,
    ) -> Option<BlocksAdjoint> {
        let (equations, bases, t) = (self.equations, &self.equations.bases, self.t);
        let at = self.dressed(set);
        let (blocks, fock) = &at.dressed;
        let mut b_bar = BlocksAdjoint::of(blocks);
        let mut f_bar = FockAdjoint::of(blocks);
        match set {
            Set::Pair(p) => {
                let t_p = &t.t2[p];
                let mut t_bar = vec![0.0; t_p.len()];
                let with_ov = out.rest.is_some();
                let mut to = |f: &dyn Fn(PairOut<'_>)| {
                    f(PairOut {
                        blocks: &mut b_bar,
                        fock: &mut f_bar,
                        t: &mut t_bar,
                        with_ov,
                    });
                };
                to(&|to| fock::parts_adjoint(blocks, t_p, &parts.fock.parts[p], to));
                to(&|to| singles::parts_adjoint(blocks, fock, t_p, &parts.singles[p], to));
                ring::parts_adjoint(blocks, &parts.ring.parts[p], &mut b_bar, with_ov);
                if equations.strong[p] {
                    let bar = &lambda.t2[p];
                    add(
                        &mut t_bar,
                        1.0,
                        &ladder_adjoint(blocks, t_p, bar, Some(&mut b_bar)),
                    );
                    let spaces = out.rest.as_mut().map(|(spaces, _)| spaces);
                    let to = Some((&mut b_bar, spaces));
                    exchange_part_adjoint(bases, p, blocks, &t.t2, bar, &mut out.t.t2, to);
                }
                add(&mut out.t.t2[p], 1.0, &t_bar);
            }
            // F̃_ai is end 0's.
            Set::Single(i) => f_bar.vo[..blocks.n].copy_from_slice(&lambda.t1[i]),
        }

        let mut undressed = out.rest.is_some().then(|| {
            let zeros = BlocksAdjoint::of(blocks);
            (zeros, FockAdjoint::of(blocks))
        });
        let (t_bar, j_bar) = dress_adjoint(
            &at.undressed.0,
            &at.dressed,
            &at.singles,
            &self.x,
            b_bar,
            f_bar,
            undressed.as_mut(),
        );
        fitted_coulomb_adjoint(blocks, &j_bar, &mut out.x);
        let spaces = out.rest.as_mut().map(|(spaces, _)| spaces);
        match set {
            Set::Pair(p) => {
                singles_in_pair_adjoint(bases, p, &t.t1, &t_bar, &mut out.t.t1, spaces);
            }
            Set::Single(i) => {
                singles_in_single_adjoint(equations, i, &t.t1, &t_bar, &mut out.t.t1, spaces);
            }
        }
        let (undressed, f_bar) = undressed?;
        if let Some((spaces, lmo_fock)) = &mut out.rest {
            let f = match set {
                Set::Pair(p) => &mut spaces.pair_fock[p],
                Set::Single(i) => &mut spaces.single_fock[i],
            };
            add(f, 1.0, &f_bar.vv);
            let ends = blocks
                .pair
                .iter()
                .zip(f_bar.oo.chunks_exact(blocks.occ.len()));
            for (&e, bar) in ends {
                for (&k, bar) in blocks.occ.iter().zip(bar) {
                    lmo_fock[k + bases.n_lmo * e] += bar;
                }
            }
        }
        Some(undressed)
    }
}
