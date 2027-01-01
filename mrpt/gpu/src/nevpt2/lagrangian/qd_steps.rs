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
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, Part, PartMut, blas_extent, part,
    part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_mcscf::home;
use fb_mcscf::zvector::{Dynamic, rotating_pairs};

use super::forward::inputs_at;
use super::w_checks::check_w;
use super::{
    Adjoints, CasPart, FockTerms, GPU0, PairRule, QdGiven, QdLagrangian, Response, Seed, Solved,
    States, Tenants, on_the_host,
};
use crate::functional::{LambdaAt, LambdaMo};
use crate::inputs::EnergyBars;
use crate::integrals::{BRead, Streamed};
use crate::nevpt2::adjoint::{WalkOnto, WalkStage, other_target};
use crate::nevpt2::qd_adjoint::{self, Handoff, QdAdjoint, QdBuilt, SeedHandoff, Seeded};

pub(super) mod downstream;
pub(super) mod own_fock;
mod stages;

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
        self.refuse_coupled(weights, dynamic.is_some(), start.is_some())?;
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
        let f = self.f;
        let (k, len) = (outs.len(), weights.len() * self.dim);
        if k > self.seeds {
            return Err(Error::config(format!(
                "nevpt2 QD Lagrangian: {k} seeds over tenants laid out for {}",
                self.seeds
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
        let (first, second) = split_at_mut(&mut self.y, len);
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
            &mut self.host,
            stage,
            &mut self.scratch,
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
        let column = seed * self.roots;
        let terms = FockTerms {
            epsilon: &qd.epsilon,
            seed: None,
            column,
            weighted: response.dynamic.is_some(),
        };
        let inactive = self.inactive(held, &point, b_mo, &terms, &mut sums, solved.inactive)?;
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
        let got = self.respond(held, &point, &cas, response, &mut sums, &mut solved)?;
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

    /// The coupled solve's refusals, before anything is enqueued, on
    /// tenants laid out with it ([`Spans::qd`](super::Spans::qd)'s `coupled`): `weights`
    /// that rotate a pair, `dynamic` weights or a `start`, none of which
    /// it takes (`fb_mcscf::coupled`, "Not taken").
    pub(super) fn refuse_coupled(&self, weights: &[f64], dynamic: bool, start: bool) -> Result<()> {
        if self.coupled.is_none() {
            return Ok(());
        }
        let what = if rotating_pairs(weights).any(|r| r) {
            format!("rotation rows, and the weights {weights:?} rotate a pair")
        } else if dynamic {
            "dynamic weights' term".to_owned()
        } else if start {
            "start λ₀".to_owned()
        } else {
            return Ok(());
        };
        Err(Error::config(format!(
            "{} QD Lagrangian: the coupled solve takes no {what}: lay the tenants out for the \
             block solve",
            self.method
        )))
    }

    /// M = Cᵀ ȳ over `roots`, the tenants' ȳ from its root `column`, `n × n`
    /// column-major on the host, M_ij = c_i · ȳ_j: one gemm on gpu0 and one
    /// read.
    fn overlaps(
        &mut self,
        held: &mut Held<'_>,
        roots: &Part<'_, f64>,
        column: usize,
    ) -> Result<Vec<f64>> {
        let (n, dim) = (roots.len() / self.dim, self.dim);
        let overlaps = self
            .overlaps
            .as_mut()
            .expect("the tenants are the QD layout, Spans::qd's");
        let ni = blas_extent("nevpt2 QD Lagrangian: the roots", n)?;
        let di = blas_extent("nevpt2 QD Lagrangian: n_det", dim)?;
        let gpu = held.gpu(GPU0);
        gpu.gemm(
            OP_T,
            OP_N,
            ni,
            ni,
            di,
            1.0,
            roots,
            di,
            &part(&self.y, column * dim, n * dim),
            di,
            0.0,
            overlaps,
            ni,
        )?;
        let end = home(&mut self.host, "nevpt2 QD Lagrangian's");
        let end = turn_read!(gpu.stream().download(end, &part(overlaps, 0, n * n))?)?;
        let got = end[..n * n].to_vec();
        self.host = Some(end);
        Ok(got)
    }

    /// Gᵀ Z over the roots on the host, `dynamic`'s G against the solve's Z
    /// (`z_o`, over the pairs): Z up into the packed pairs, one gemv on
    /// gpu0 and one read.
    fn along_gradients(
        &mut self,
        held: &mut Held<'_>,
        dynamic: &Dynamic<'_>,
        z_o: &[f64],
    ) -> Result<Vec<f64>> {
        let (n, count) = (self.roots, self.count);
        let ni = blas_extent("nevpt2 QD Lagrangian: the roots", n)?;
        let ci = blas_extent("nevpt2 QD Lagrangian: the pairs", count)?;
        let gpu = held.gpu(GPU0);
        let mut end = home(&mut self.host, "nevpt2 QD Lagrangian's");
        end[..count].copy_from_slice(z_o);
        end = turn_read!(gpu.stream().upload(&mut self.packed, end)?)?;
        let overlaps = self
            .overlaps
            .as_mut()
            .expect("the tenants are the QD layout, Spans::qd's");
        gpu.gemv(
            OP_T,
            ci,
            ni,
            1.0,
            &dynamic.gradients,
            ci,
            &part(&self.packed, 0, count),
            0.0,
            &mut part_mut(overlaps, 0, n),
        )?;
        let end = turn_read!(gpu.stream().download(end, &part(overlaps, 0, n))?)?;
        let got = end[..n].to_vec();
        self.host = Some(end);
        Ok(got)
    }
}
