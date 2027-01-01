//! Runs the W form's steps behind its entry points: E\[W\] backwards over
//! the seeds, then each seed's rest, the dynamic weights' steps among them.
//!
//! # Dynamic weights
//!
//! [`Tenants::qd_lagrangian_dynamic`] is the W form at a dynamically
//! weighted average (`docs/nevpt2_gradient.md`, "Dynamic weights"), the
//! weights the converged w(E) and W′ = ∂w/∂E at the roots' energies
//! ([`DynamicWeights::jacobian`](fb_mcscf::dynamic_weights::DynamicWeights::jacobian)).
//! Its steps are the fixed-weight ones at those weights, with three more:
//!
//! - **q** after step 4: p_r = ∂(E\[W\] + Φ^SA)/∂w_r = ⟨γ̄_SA, γ_r⟩ +
//!   ⟨𝒲, γ_r⟩, `qd_adjoint`'s weight bars and Φ's off ⟨c_r, y^c_r⟩ =
//!   2 w_r ⟨𝒲, γ_r⟩ (the roots' overlaps with ȳ before and after
//!   [`zc::adjoint_batched`] adds y^c), then **q = W′ᵀ p**. Σ_s q_s E_s joins the
//!   functional: b_o's CAS part is taken at the mix ρ + q, g^ρ + Σ_s q_s
//!   g_s since q sums to 0 and the core is ω's. The CI and rotation rows
//!   and z^c are the fixed-weight ones. A folded solve's s e takes no q.
//! - **The solve** in the gradient's orientation,
//!   [`BlockTenants::solve_transposed`](fb_mcscf::zvector::BlockTenants::solve_transposed) over the caller's G and the roots'
//!   Z-vectors: `(J + G W′ᵀ Gᵀ) z = −b̃`.
//! - **u = W′ᵀ a**, a = Gᵀ Z (one gemv), and the mix **ρ + q + u**, which
//!   the gate is taken at and the derivative pass takes. q and u each sum
//!   to 0, so the mix sums to tr W. u is linear in Z, so a folded solve's
//!   is the functional's plus s times e's.
//!
//! With W′ = 0 every step is the fixed weights'.

use fb_ci::rdm::Parity;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;

use super::forward::inputs_at;
use super::{GPU0, QdGiven, QdLagrangian, Seed, States, Tenants, on_the_host};
use crate::functional::{LambdaAt, LambdaMo};
use crate::inputs::EnergyBars;
use crate::integrals::{BRead, Streamed};
use crate::lagrangian::{
    Adjoints, CasPart, FockTerms, PairRule, Response, Solved, W_SYMMETRY, check_w,
};
use crate::nevpt2::adjoint::{WalkOnto, WalkStage, other_target};
use crate::nevpt2::qd_adjoint::{self, Handoff, QdAdjoint, QdBuilt, SeedHandoff, Seeded};

impl<'a> Tenants<'a> {
    /// [`Self::qd_lagrangian`]'s and [`Self::qd_lagrangian_dynamic`]'s
    /// body, the dynamic weights' steps with `response`'s `dynamic`: E\[W\]
    /// backwards at one seed, then its rest.
    #[track_caller]
    pub(super) fn qd_body<T, H: DeviceSliceMut<f64>, X: DeviceSliceMut<f64>>(
        &mut self,
        given: QdGiven<'_, '_, '_, '_, '_, 'a>,
        parity: Parity,
        walk: impl FnOnce(
            &GpuResources,
            &QdBuilt<'_>,
            Option<&Streamed<'_, PinnedScratch<'a, f64>>>,
            &mut [EnergyBars<'_>],
            WalkOnto<'_, '_, PinnedScratch<'a, f64>>,
            &mut Handoff<'_>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        response: Response<'_, '_, '_, '_>,
        mut sums: Adjoints<'_, H, LambdaAt<'_>, X>,
        solved: Solved<'_>,
    ) -> Result<QdLagrangian<T>> {
        let QdGiven {
            held,
            point,
            mut b,
            w,
        } = given;
        let weights = point.weights;
        let (dynamic, start) = (response.dynamic, response.start);
        self.downstream
            .refuse_coupled(weights, dynamic.is_some(), start.is_some())?;
        let omega = check_w(w, weights)?;
        let len = sums.h_bar.len();
        let mut outs = [(part_mut(&mut *sums.h_bar, 0, len), sums.lambda.reborrow())];
        let states = States {
            strings: point.strings,
            roots: point.roots,
            parity,
            weights,
        };
        let (walked, epsilon, mut each) = self.backwards(
            held,
            point.h_mo,
            b.reborrow(),
            &states,
            |gpu, built, source, sets, ontos, handoff, host, scratch| {
                let onto = ontos.into_iter().next().ok_or_else(other_target)?;
                let bars = sets.first_mut().ok_or_else(other_target)?;
                let mut one =
                    |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| handoff(0, bra, ket, got);
                walk(gpu, built, source, bars, onto, &mut one, host, scratch)
            },
            &mut outs,
        )?;
        let (gamma_bar, weight_bars) = each.swap_remove(0);
        let backwards = QdAdjoint {
            walked,
            epsilon,
            gamma_bar,
            weight_bars,
        };
        let seed = Seed {
            at: 0,
            backwards,
            omega,
            uniform: false,
        };
        let given = QdGiven { held, point, b, w };
        self.rest(given, seed, response, sums, solved)
    }

    /// Step 2, E\[W\] backwards over `outs.len()` seeds, one walk: h̄, Λ,
    /// every root's ȳ (into the seed's run of the tenants' ȳ) and ε_SA,
    /// over the forward's arrays where they are this point's
    /// ([`qd_adjoint::adjoint_in_seeds`]).
    pub(super) fn backwards<T>(
        &mut self,
        held: &mut Held<'_>,
        h_mo: Part<'_, f64>,
        b: BRead<'_, '_, PinnedScratch<'a, f64>>,
        states: &States<'_>,
        walk: impl FnOnce(
            &GpuResources,
            &QdBuilt<'_>,
            Option<&Streamed<'_, PinnedScratch<'a, f64>>>,
            &mut [&mut [EnergyBars<'_>]],
            Vec<WalkOnto<'_, '_, PinnedScratch<'a, f64>>>,
            &mut SeedHandoff<'_>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        outs: &mut [(PartMut<'_, f64>, LambdaAt<'_>)],
    ) -> Result<Seeded<T>> {
        let States {
            strings,
            roots,
            parity,
            weights,
        } = *states;
        let f = self.downstream.f;
        let (k, len) = (outs.len(), weights.len() * self.downstream.dim);
        if k > self.downstream.seeds {
            return Err(Error::config(format!(
                "nevpt2 QD Lagrangian: {k} seeds over tenants laid out for {}",
                self.downstream.seeds
            )));
        }
        let host = |o: &(PartMut<'_, f64>, LambdaAt<'_>)| matches!(o.1, LambdaAt::Rows(_));
        if self.stage.is_some() != matches!(b, BRead::Owned(_))
            || (self.stage.is_some() && !outs.iter().all(host))
        {
            return Err(on_the_host());
        }
        let b_len = f.counts.aux * f.n_mo() * f.n_mo();
        let inputs = inputs_at(h_mo, b.lent(b_len)?, strings.0, strings.1, roots);
        let note = (self.forward.take()).filter(|was| was.at == inputs && was.weights == weights);
        let forward = note.as_ref().map(|was| was.epsilon.clone());
        // The walk backwards reads the arrays and writes none: a held note
        // outlives this read.
        self.forward = note.filter(|was| was.held);
        let _backwards = scope!("E[W] backwards");
        // Each seed's ȳ, a run of the tenants', the first's then the
        // second's.
        let (first, second) = split_at_mut(&mut self.downstream.y, len);
        let ys = [first, second];
        let mut seats: Vec<qd_adjoint::Out<'_>> = outs
            .iter_mut()
            .zip(ys)
            .map(|((h, l), y)| {
                let len = h.len();
                (part_mut(h, 0, len), l.reborrow(), y)
            })
            .collect();
        let gpu: &GpuResources = held.gpu(GPU0);
        let (mut slots, rest) = match self.stage.as_mut() {
            Some(stage) => {
                let len = stage.slots.len();
                (
                    Some(part_mut(&mut stage.slots, 0, len)),
                    Some((stage.ends.each_mut(), stage.beside)),
                )
            }
            None => (None, None),
        };
        let (b_mo, owner) = match b {
            BRead::Lent(b_mo) => (Some(b_mo), None),
            BRead::Owned(owner) => (None, Some(owner)),
        };
        let stage = slots
            .as_mut()
            .zip(rest)
            .zip(owner)
            .map(|((slots, (ends, beside)), b)| {
                let stage = WalkStage {
                    slots,
                    ends,
                    beside,
                };
                (stage, b)
            });
        qd_adjoint::adjoint_in_seeds(
            gpu,
            &f,
            weights,
            (h_mo, b_mo),
            strings,
            (&roots, parity),
            |built, source, sets, ontos, handoff, host, scratch| {
                walk(gpu, built, source, sets, ontos, handoff, host, scratch)
            },
            (&mut self.arrays, &mut self.bars),
            &mut seats,
            &mut self.downstream.host,
            stage,
            &mut self.downstream.scratch,
            forward,
        )
    }

    /// Steps 3 to 7 at `seed` of the last [`Self::backwards`], which holds
    /// its answer: z^c, Φ^SA, X and A, τ and ζ, the right-hand sides, the
    /// Z-vector and the gate, over the seed's h̄, Λ and ȳ; with `response`'s
    /// `extra`, (e, s), the folded solve, s e added to b_o and no gate; from
    /// its `start`, (Z, z, Θ), the solve's own layout; with the seed's
    /// `uniform` the uniform perturber space's pairs.
    #[track_caller]
    pub(super) fn rest<T, H: DeviceSliceMut<f64>, X: DeviceSliceMut<f64>>(
        &mut self,
        given: QdGiven<'_, '_, '_, '_, '_, 'a>,
        seed: Seed<T>,
        response: Response<'_, '_, '_, '_>,
        mut sums: Adjoints<'_, H, LambdaAt<'_>, X>,
        mut solved: Solved<'_>,
    ) -> Result<QdLagrangian<T>> {
        let QdGiven {
            held,
            point,
            b: b_mo,
            w,
        } = given;
        let Seed {
            at: seed,
            backwards: qd,
            omega,
            uniform,
        } = seed;
        let column = seed * self.downstream.roots;
        let terms = FockTerms {
            epsilon: &qd.epsilon,
            seed: None,
            column,
            weighted: response.dynamic.is_some(),
        };
        let inactive =
            self.downstream
                .inactive(held, &point, b_mo, &terms, &mut sums, solved.inactive)?;
        // p_r = ⟨γ̄_SA, γ_r⟩ + ⟨𝒲, γ_r⟩.
        let p: Vec<f64> = (inactive.p.iter().zip(&qd.weight_bars))
            .map(|(phi, bar)| bar + phi)
            .collect();
        let cas = CasPart {
            v: w,
            omega,
            pairs: match (uniform, omega == 0.0) {
                (false, _) => PairRule::Divided,
                (true, false) => PairRule::Whole,
                (true, true) => PairRule::WholeDivided,
            },
            p: &p,
            column,
        };
        let got = self
            .downstream
            .respond(held, &point, &cas, response, &mut sums, &mut solved)?;
        Ok(QdLagrangian {
            walked: qd.walked,
            epsilon: qd.epsilon,
            mix: got.mix,
            p,
            a: got.a,
            q: got.q,
            u: got.u,
            omega,
            multipliers: inactive.multipliers,
            phi: inactive.phi,
            products: got.products,
            residual: got.residual,
            asymmetry: got.asymmetry,
            tau: got.tau,
        })
    }
}

/// Whether the symmetric `n × n` `w` is a state's, W² = W within
/// [`W_SYMMETRY`] an element: at trace 1, u uᵀ for a unit u.
fn is_state(w: &[f64], n: usize) -> bool {
    (0..n * n).all(|at| {
        let (i, j) = (at % n, at / n);
        let square: f64 = (0..n).map(|k| w[i + n * k] * w[k + n * j]).sum();
        (square - w[at]).abs() <= W_SYMMETRY
    })
}

/// The uniform Lagrangian's W ([`check_w`]'s ω): a state's, trace 1 and
/// W² = W within [`W_SYMMETRY`], or a coupling's, trace 0.
#[expect(
    clippy::float_cmp,
    reason = "check_w returns the literal 1.0 for a trace it took as a state's"
)]
pub(super) fn uniform_w(w: &[f64], weights: &[f64]) -> Result<f64> {
    let omega = check_w(w, weights)?;
    if omega == 1.0 && !is_state(w, weights.len()) {
        return Err(Error::config(
            "nevpt2 QD Lagrangian: the uniform perturber space's takes a state's W, u uᵀ, or \
             a coupling's, of trace 0",
        ));
    }
    Ok(omega)
}
