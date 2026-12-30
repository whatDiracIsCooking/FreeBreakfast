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

use fb_basis::BasisSet;
use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, Part, PartMut, blas_extent, part,
    part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::gradient::split_pairs;
use fb_mcscf::home;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::{Dynamic, Lambda, rotating_pairs};

use super::forward::inputs_at;
use super::gate::{Over, Source, refuse};
use super::w_checks::{check_w, uniform_pairs};
use super::{GPU0, QdLagrangian, Tenants, log_zvector, on_the_host};
use crate::integrals::Streamed;
use crate::nevpt2::adjoint::{BRead, LambdaAt, LambdaMo, WalkOnto, orbital_source, other_target};
use crate::nevpt2::qd_adjoint::{self, Handoff, QdAdjoint, QdBuilt, SeedHandoff, Seeded};
use crate::nevpt2::sc_adjoint::EnergyBars;
use crate::nevpt2::zc;

impl<'a> Tenants<'a> {
    /// [`Self::qd_lagrangian`]'s and [`Self::qd_lagrangian_dynamic`]'s
    /// body, the dynamic weights' steps with `dynamic`: E\[W\] backwards at
    /// one seed, then its rest.
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, W, the walk, the solve, the outputs and the weights"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    #[track_caller]
    pub(super) fn qd_body<T>(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, mut b): (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            BRead<'_, '_, PinnedScratch<'a, f64>>,
        ),
        (strings, (roots, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        (weights, energies, w): (&[f64], &[f64], &[f64]),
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
        solve: (&mut RelaxedHessian<'_, '_>, &[f64], f64),
        (h_bar, mut lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            LambdaAt<'_>,
            &mut impl DeviceSliceMut<f64>,
        ),
        into: (&mut [f64], &mut [f64], &mut [f64], &mut [f64], &mut [f64]),
        (dynamic, extra, start): (
            Option<&Dynamic<'_>>,
            Option<(&[f64], f64)>,
            Option<(&[f64], &[f64], &[f64])>,
        ),
    ) -> Result<QdLagrangian<T>> {
        self.refuse_coupled(weights, dynamic.is_some(), start.is_some())?;
        let omega = check_w(w, weights)?;
        let len = h_bar.len();
        let mut outs = [(part_mut(h_bar, 0, len), lambda.reborrow())];
        let (walked, epsilon, mut each) = self.backwards(
            held,
            (h_mo, b.reborrow()),
            (strings, (roots, parity)),
            weights,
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
        self.rest(
            manager,
            (dims, basis),
            held,
            (c, h_ao, h_mo, b),
            (strings, roots),
            (weights, energies, w, omega),
            (0, backwards, false),
            solve,
            (h_bar, lambda, x),
            into,
            (dynamic, extra, start),
        )
    }

    /// Step 2, E\[W\] backwards over `outs.len()` seeds, one walk: h̄, Λ,
    /// every root's ȳ (into the seed's run of the tenants' ȳ) and ε_SA,
    /// over the forward's arrays where they are this point's
    /// ([`qd_adjoint::adjoint_in_seeds`]).
    pub(super) fn backwards<T>(
        &mut self,
        held: &mut Held<'_>,
        (h_mo, b): (Part<'_, f64>, BRead<'_, '_, PinnedScratch<'a, f64>>),
        (strings, (roots, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        weights: &[f64],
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
        let inputs = inputs_at(
            (h_mo, b.lent(f.counts.aux * f.n_mo() * f.n_mo())?),
            strings,
            roots,
        );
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
        let (mut slots, ends) = match self.stage.as_mut() {
            Some(stage) => {
                let len = stage.slots.len();
                (
                    Some(part_mut(&mut stage.slots, 0, len)),
                    Some(stage.ends.each_mut()),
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
            .zip(ends)
            .zip(owner)
            .map(|((s, e), b)| (s, e, b));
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

    /// Steps 3 to 7 at seed `seed` of the last [`Self::backwards`], its
    /// answer `qd`: z^c, Φ^SA, X and A, τ and ζ, the right-hand sides, the
    /// Z-vector and the gate, over the seed's h̄, Λ and ȳ; with `extra`'s
    /// (e, s) the folded solve, s e added to b_o and no gate; from `start`,
    /// (Z, z, Θ), the solve's own layout; with `uniform` the uniform
    /// perturber space's pairs.
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, W, the seed, the solve, the outputs and the weights"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "the point's fields, as the Lagrangian takes them"
    )]
    #[expect(clippy::too_many_lines, reason = "the module's steps, in order")]
    #[track_caller]
    pub(super) fn rest<T>(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, b_mo): (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            BRead<'_, '_, PinnedScratch<'a, f64>>,
        ),
        (strings, roots): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
        (weights, energies, w, omega): (&[f64], &[f64], &[f64], f64),
        (seed, qd, uniform): (usize, QdAdjoint<T>, bool),
        (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
        (h_bar, mut lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            LambdaAt<'_>,
            &mut impl DeviceSliceMut<f64>,
        ),
        (inactive, z_o, z_c, theta, zeta): (
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
        ),
        (dynamic, extra, start): (
            Option<&Dynamic<'_>>,
            Option<(&[f64], f64)>,
            Option<(&[f64], &[f64], &[f64])>,
        ),
    ) -> Result<QdLagrangian<T>> {
        let f = self.f;
        let n = weights.len();
        let (m, nc) = (f.n_mo(), f.frozen + f.counts.core);
        let (mm, dim, count) = (m * m, self.dim, self.count);
        let (len, pairs) = (n * dim, n * (n - 1) / 2);
        let y_at = seed * len;
        let mix: Vec<f64> = (0..n).map(|r| w[r + n * r]).collect();

        // 3. A^corr, z^c over it and ε_SA, Φ^SA added, X and A of the sums.
        let source_scope = scope!("orbital source");
        orbital_source(
            manager,
            (dims, basis),
            held,
            &f,
            c,
            (h_mo, part(h_bar, 0, mm), lambda.read()),
            (&mut part_mut(x, 0, mm), &mut self.a),
            &mut self.host,
            &mut self.scratch,
        )?;
        drop(source_scope);
        let zc_scope = scope!("z^c");
        let stream = held.gpu(GPU0).stream();
        let end = home(&mut self.host, "nevpt2 QD Lagrangian's");
        let mut end = turn_read!(stream.download(end, &part(&self.a, 0, mm))?)?;
        let multipliers = zc::multipliers(&f, &end[..mm], &qd.epsilon, inactive)?;
        end[..mm].copy_from_slice(inactive);
        self.host = Some(turn_read!(stream.upload(&mut self.z, end)?)?);
        // With dynamic weights, E[W]'s own c_r · ȳ_r, before y^c joins ȳ.
        let before = match dynamic {
            Some(_) => self.overlaps(held, &roots, seed)?,
            None => Vec::new(),
        };
        drop(zc_scope);
        let zc_adjoint = scope!("z^c adjoint");
        let phi = zc::adjoint_batched(
            held.gpu(GPU0),
            &f,
            (h_mo, b_mo),
            (&mut self.sigma, strings),
            (weights, roots),
            part(&self.z, 0, mm),
            (
                h_bar,
                lambda.reborrow(),
                &mut part_mut(&mut self.y, y_at, len),
                &mut self.w_act,
            ),
            (&mut self.host, &mut self.work[..]),
            &mut self.scratch,
        )?;
        drop(zc_adjoint);
        let source_scope = scope!("orbital source");
        orbital_source(
            manager,
            (dims, basis),
            held,
            &f,
            c,
            (h_mo, part(h_bar, 0, mm), lambda.read()),
            (&mut part_mut(x, 0, mm), &mut self.a),
            &mut self.host,
            &mut self.scratch,
        )?;

        drop(source_scope);
        // 4. τ and ζ from M_ij = c_i · ȳ_j.
        let b_scope = scope!("right-hand side");
        let along = self.overlaps(held, &roots, seed)?;
        let (b_o, rest) = self.work.split_at_mut(count);
        let (b_c, rest) = rest.split_at_mut(len);
        let (b_theta, rest) = rest.split_at_mut(pairs);
        let tau = &mut rest[..pairs];
        // The uniform space: E[W]'s reference block whole, its pairs' τ
        // vanishing analytically at a state's W.
        let dropped = if uniform {
            uniform_pairs(&along, (weights, energies, w, omega), (tau, zeta))?
        } else {
            split_pairs(&along, (weights, energies), (tau, zeta))?;
            0.0
        };

        // With dynamic weights, q = W′ᵀ p, p_r = ⟨γ̄_SA, γ_r⟩ + ⟨𝒲, γ_r⟩,
        // Φ's from ⟨c_r, y^c_r⟩ = 2 w_r ⟨𝒲, γ_r⟩; b_o's CAS part at ρ + q.
        let jacobian = dynamic.map(|d| d.weights.0.jacobian(energies));
        // W′ᵀ v over the roots, zero at fixed weights.
        let transposed = |v: &[f64]| -> Vec<f64> {
            (0..n)
                .map(|s_| {
                    jacobian.as_ref().map_or(0.0, |w_prime| {
                        (0..n).map(|r| w_prime[r + n * s_] * v[r]).sum()
                    })
                })
                .collect()
        };
        let p: Vec<f64> = before
            .iter()
            .step_by(n + 1)
            .enumerate()
            .map(|(r, before)| {
                let phi_r = (along[r + n * r] - before) / (2.0 * weights[r]);
                qd.weight_bars[r] + phi_r
            })
            .collect();
        let mut q = transposed(&p);
        if self.without_q_and_u {
            q.fill(0.0);
        }
        let explicit: Vec<f64> = mix.iter().zip(&q).map(|(m, q)| m + q).collect();

        // 5. b_c,r = ȳ_r − Σ_s (c_s · ȳ_r) c_s, then b_Θ, then b_o.
        let mut rotations = 0;
        for (at, rotates) in rotating_pairs(weights).enumerate() {
            if rotates {
                b_theta[rotations] = tau[at];
                rotations += 1;
            }
        }
        let stream = held.gpu(GPU0).stream();
        let end = home(&mut self.host, "nevpt2 QD Lagrangian's");
        let end = turn_read!(stream.download(end, &part(&self.y, y_at, len))?)?;
        b_c.copy_from_slice(&end[..len]);
        let scale = fb_core::primitives::max_abs(b_c);
        let tau_scaled = if dropped > 0.0 { dropped / scale } else { 0.0 };
        let end = turn_read!(stream.download(end, &roots)?)?;
        for r in 0..n {
            for s_ in 0..n {
                let dot = along[s_ + n * r];
                for (b, cs) in b_c[r * dim..(r + 1) * dim]
                    .iter_mut()
                    .zip(&end[s_ * dim..(s_ + 1) * dim])
                {
                    *b -= dot * cs;
                }
            }
        }
        self.host = Some(end);
        let gate = (self.gate.as_mut()).expect("the tenants are the QD layout, Spans::qd's");
        gate.rho_gradient(
            manager,
            (dims, basis),
            held,
            &f,
            (c, h_ao),
            strings,
            &Over {
                roots,
                dim,
                weights,
                mix: &explicit,
                omega,
                zeta: &*zeta,
                theta: &[],
            },
            b_o,
            &mut self.scratch,
        )?;
        let gpu = held.gpu(GPU0);
        Pairs::new(m, nc, f.counts.act)?.pack(gpu, &self.a, &mut self.packed)?;
        let end = home(&mut self.host, "nevpt2 QD Lagrangian's");
        let end = turn_read!(gpu.stream().download(end, &part(&self.packed, 0, count))?)?;
        for (b, a) in b_o.iter_mut().zip(&end[..count]) {
            *b += a;
        }
        self.host = Some(end);
        if let Some((extra, scale)) = extra {
            for (b, e) in b_o.iter_mut().zip(extra) {
                *b += scale * e;
            }
        }

        drop(b_scope);
        // 6. The Z-vector, one column, its unreduced residual held; with
        // dynamic weights in the gradient's orientation.
        let solve_scope = scope!("Z-vector");
        let before = relaxed.counts();
        let (mut products, mut residuals) = ([0], [0.0]);
        let mut into = Lambda {
            orbital: z_o,
            ci: z_c,
            theta,
            products: &mut products,
            residuals: &mut residuals,
        };
        let rhs = (&b_o[..], &b_c[..], &b_theta[..rotations]);
        // The control solves the fixed-weight system: W′ = 0 drops the
        // weights' term from H̃.
        match (dynamic.filter(|_| !self.without_q_and_u), &mut self.coupled) {
            (Some(d), _) => self
                .block
                .solve_transposed(held, relaxed, rhs, diagonal, tolerance, d, start, &mut into)?,
            (None, Some((solve, h0))) => {
                // diag(H₀) over the full layout, the CI rows' preconditioner.
                let gpu = held.gpu(GPU0);
                relaxed.ci_diagonal(gpu, &mut part_mut(h0, 0, dim))?;
                let end = home(&mut self.host, "nevpt2 QD Lagrangian's");
                let end = turn_read!(gpu.stream().download(end, &part(h0, 0, dim))?)?;
                let ci_diagonal = end[..dim].to_vec();
                self.host = Some(end);
                solve.solve(
                    held,
                    relaxed,
                    (rhs.0, rhs.1),
                    (&roots, energies),
                    (diagonal, &ci_diagonal),
                    &[tolerance],
                    &mut into,
                )?
            }
            (None, None) => self.block.solve(
                held, relaxed, rhs, diagonal, tolerance, None, start, &mut into,
            )?,
        };
        drop(solve_scope);
        log_zvector(
            "nevpt2 QD Lagrangian",
            products[0],
            before,
            relaxed.counts(),
        );
        let residual = residuals[0];
        if residual.is_nan() || residual > tolerance {
            return Err(Error::numerical(format!(
                "nevpt2 QD Lagrangian: the Z-vector's unreduced residual is {residual:.3e} after \
                 {} products, above the response tolerance {tolerance:e}",
                products[0]
            )));
        }

        // u = W′ᵀ a, a = Gᵀ Z (the solve's), and the mix ρ + q + u.
        let a = match dynamic {
            Some(d) => self.along_gradients(held, d, z_o)?,
            None => Vec::new(),
        };
        let mut u = transposed(&a);
        if self.without_q_and_u {
            u.fill(0.0);
        }
        let mix: Vec<f64> = (0..n).map(|r| mix[r] + q[r] + u[r]).collect();

        // 7. The gate, on the summed A, at the mix's and ζ's RDMs; not of
        // a folded solve's multipliers.
        if extra.is_some() && self.gated && !self.folded {
            log::warn!(
                "nevpt2 QD Lagrangian: a folded solve's multipliers are not its Lagrangian's: \
                 its symmetry gate is skipped, its six blocks reported as zeros"
            );
            self.folded = true;
        }
        let gate_scope = scope!("gate");
        let worst = match (self.gated && extra.is_none(), self.gate.as_mut()) {
            (true, Some(gate)) => gate.residues(
                manager,
                (dims, basis),
                held,
                &f,
                (c, h_ao),
                strings,
                &Over {
                    roots,
                    dim,
                    weights,
                    mix: &mix,
                    omega,
                    zeta: &*zeta,
                    theta: &*theta,
                },
                Source::Device(part(&self.a, 0, mm)),
                (&*z_o, &*z_c),
                &mut self.scratch,
            )?,
            _ => [0.0; 6],
        };
        drop(gate_scope);
        // The control's Lagrangian is not stationary: its gate is reported.
        let asymmetry = match self.without_q_and_u {
            true => worst,
            false => refuse(&worst)?,
        };
        Ok(QdLagrangian {
            asymmetry,
            walked: qd.walked,
            epsilon: qd.epsilon,
            mix,
            p,
            a,
            q,
            u,
            omega,
            multipliers,
            phi,
            products: products[0],
            residual,
            tau: tau_scaled,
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
            "nevpt2 QD Lagrangian: the coupled solve takes no {what}: lay the tenants out for \
             the block solve"
        )))
    }

    /// M = Cᵀ ȳ over the roots, seed `seed`'s ȳ, `n × n` column-major on
    /// the host, M_ij = c_i · ȳ_j: one gemm on gpu0 and one read.
    fn overlaps(
        &mut self,
        held: &mut Held<'_>,
        roots: &Part<'_, f64>,
        seed: usize,
    ) -> Result<Vec<f64>> {
        let (n, dim) = (self.roots, self.dim);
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
            &part(&self.y, seed * n * dim, n * dim),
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
