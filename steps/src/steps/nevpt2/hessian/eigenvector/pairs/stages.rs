//! The pair loop's stages, each a method of [`Carved`] at the point
//! ([`At`]): with dynamic weights the roots' Z-vectors, the QD point's
//! spectrum, then a pair's Lagrangian, its copies, its pass, its h_PQ on
//! the host and its keeps.

use fb_ci::rdm::Parity;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::GradientInto;
use fb_mcscf::gradient::MoAdjoint;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mrpt::nevpt2::adjoint::BRead;
use fb_mrpt::nevpt2::lagrangian::QdLagrangian;

use super::super::files::Nevpt2EigenvectorResponseOutput;
use super::carved::{At, Carved, Given};
use crate::steps::GPU0;
use crate::steps::casscf::gradient::passes;
use crate::steps::nevpt2::response::nac::{
    Ci, Ends, LambdaEnd, Numerator, Pq, Reference, Solve, Walk, numerator,
};
use crate::steps::nevpt2::response::{multipliers, spectrum};

impl Carved<'_> {
    /// With dynamic weights, G and every root's Z-vector, once.
    ///
    /// # Errors
    /// The roots' solve's.
    pub(super) fn solve_roots(
        &mut self,
        held: &mut Held<'_>,
        at: &At<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
    ) -> Status {
        let (g, shared) = (at.g, at.g.reads.shared);
        if let Some(roots) = self.roots.as_mut() {
            let _solve = scope!(info, "the roots' Z-vectors");
            let r = g.reads.casscf.weights().len();
            let mut residuals: Vec<f64> = (0..r).map(|_| 0.0).collect();
            let b_at = match g.uniform {
                true => BRead::from(&mut self.b_end),
                false => BRead::from(at.integrals.1),
            };
            roots.solve(
                held,
                &Reference {
                    manager: g.reads.manager,
                    dims: &shared.dims.eri,
                    basis: &shared.basis,
                    c: g.c,
                    h: g.reads.h,
                    h_mo: at.integrals.0,
                    b: b_at,
                    ci: Ci {
                        strings: at.strings,
                        vectors: g.vectors,
                        parity: Parity::None,
                    },
                    weights: g.reads.casscf.weights(),
                    energies: g.reads.casscf.energies(),
                },
                crate::steps::nevpt2::response::dynamic::Active {
                    n_core: g.nc,
                    n_act: g.a,
                    integrals: (at.e_core, at.into),
                },
                Solve {
                    relaxed,
                    diagonal: at.diagonal,
                    tolerance: g.tolerance,
                    start: None,
                    dynamic: None,
                },
                &mut residuals,
            )?;
            let worst = residuals.iter().fold(0.0_f64, |m, v| m.max(*v));
            log::info!("the roots' Z-vectors' largest residual {worst:.1e}");
        }
        Ok(())
    }

    /// H_eff's eigenvalues and eigenvectors at the QD point.
    ///
    /// # Errors
    /// [`spectrum`]'s.
    pub(super) fn spectrum(&mut self, held: &mut Held<'_>, at: &At<'_>) -> Result<[Vec<f64>; 2]> {
        let (g, casscf) = (at.g, at.g.reads.casscf);
        let b_at = match g.uniform {
            true => BRead::from(&mut self.b_end),
            false => BRead::from(at.integrals.1),
        };
        let (_, eigenvalues, eigenvectors) = spectrum(
            &mut self.lagrange,
            held,
            Reference {
                manager: g.reads.manager,
                dims: &g.reads.shared.dims.eri,
                basis: &g.reads.shared.basis,
                c: g.c,
                h: g.reads.h,
                h_mo: at.integrals.0,
                b: b_at,
                ci: Ci {
                    strings: at.strings,
                    vectors: at.roots,
                    parity: Parity::None,
                },
                weights: casscf.weights(),
                energies: casscf.energies(),
            },
            Walk {
                pc: at.floor,
                counts: &at.counts,
                uniform: g.uniform,
                host_info: &mut self.host_info,
                info: &mut self.info,
                perturbers: &mut self.perturbers[..],
            },
            g.f,
        )?;
        Ok([eigenvalues, eigenvectors])
    }

    /// The Lagrangian of the pair `states` at H_eff's `eigen` values and
    /// vectors ([`numerator`]): z^c and the multipliers into their host
    /// ends, h̄, Λ and X into the adjoint's tenants.
    ///
    /// # Errors
    /// [`numerator`]'s.
    pub(super) fn lagrangian(
        &mut self,
        held: &mut Held<'_>,
        at: &At<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        states: [usize; 2],
        eigen: &[Vec<f64>; 2],
    ) -> Result<Numerator> {
        let (g, shared, casscf) = (at.g, at.g.reads.shared, at.g.reads.casscf);
        let (weights, energies) = (casscf.weights(), casscf.energies());
        let [h_bar_d, lambda_d, x_d] = &mut self.adjoint;
        let b_at = match g.uniform {
            true => BRead::from(&mut self.b_end),
            false => BRead::from(at.integrals.1),
        };
        let lambda_at = match g.uniform {
            true => LambdaEnd::Host(&mut self.lambda[..]),
            false => LambdaEnd::Device(lambda_d),
        };
        let roots = self.roots.as_ref();
        numerator(
            Pq {
                states: (states[0], states[1]),
                eigenvalues: &eigen[0],
                eigenvectors: &eigen[1],
                mult_ediff: false,
            },
            &mut self.lagrange,
            held,
            Reference {
                manager: g.reads.manager,
                dims: &shared.dims.eri,
                basis: &shared.basis,
                c: g.c,
                h: g.reads.h,
                h_mo: at.integrals.0,
                b: b_at,
                ci: Ci {
                    strings: at.strings,
                    vectors: at.roots,
                    parity: Parity::None,
                },
                weights,
                energies,
            },
            Walk {
                pc: at.floor,
                counts: &at.counts,
                uniform: g.uniform,
                host_info: &mut self.host_info,
                info: &mut self.info,
                perturbers: &mut self.perturbers[..],
            },
            Solve {
                relaxed,
                diagonal: at.diagonal,
                tolerance: g.tolerance,
                start: None,
                dynamic: roots.map(|roots| roots.dynamic(energies)).as_ref(),
            },
            Ends {
                h_bar: h_bar_d,
                lambda: lambda_at,
                x: x_d,
                zc: &mut self.zc[..],
                z_o: &mut self.h_zo[..],
                z_c: &mut self.h_zc[..],
            },
        )
    }

    /// Z and z up, h̄, Λ and X down, each host end read back.
    ///
    /// # Errors
    /// A copy's or a read's failure.
    pub(super) fn copies(mut self, held: &mut Held<'_>, g: &Given<'_>) -> Result<Self> {
        let (m2, q) = (g.n * g.n, g.q);
        let [h_bar_d, lambda_d, x_d] = &self.adjoint;
        let on = held.gpu(GPU0).stream();
        self.h_zo = turn_read!(on.upload(&mut self.z_o, self.h_zo)?)?;
        self.h_zc = turn_read!(on.upload(&mut self.z_c, self.h_zc)?)?;
        self.h_bar = turn_read!(on.download(self.h_bar, &part(h_bar_d, 0, m2))?)?;
        // The uniform Lagrangian left Λ on its host end.
        if !g.uniform {
            self.lambda = turn_read!(on.download(self.lambda, &part(lambda_d, 0, q * m2))?)?;
        }
        self.x = turn_read!(on.download(self.x, &part(x_d, 0, m2))?)?;
        Ok(self)
    }

    /// ζ and Θ as the pass takes them ([`multipliers`]), the pass at the
    /// pair's `lagrangian` and the host adjoint
    /// ([`fb_mcscf::gradient::Tenants::with_adjoint`]), then D and W down
    /// ([`passes::download`]).
    ///
    /// # Errors
    /// The pass's, a copy's or a read's failure.
    pub(super) fn pass(
        mut self,
        held: &mut Held<'_>,
        at: &At<'_>,
        lagrangian: &Numerator,
    ) -> Result<Self> {
        let (g, shared) = (at.g, at.g.reads.shared);
        let (m, a, weights) = (g.n, g.a, g.reads.casscf.weights());
        let (zeta, rotating) = (&lagrangian.zeta, &lagrangian.theta);
        let ends = (&mut self.pairs[..], &mut self.theta[..]);
        multipliers(weights, zeta, rotating, ends);
        self.body.with_adjoint(
            g.reads.manager,
            (&shared.dims.eri, (&shared.basis, g.reads.aux)),
            held,
            (g.c, m),
            (g.nc, a),
            (at.strings, g.vectors, weights),
            (&lagrangian.got.mix, Some(&self.pairs[..])),
            (
                part(&self.z_o, 0, g.count),
                part(&self.z_c, 0, weights.len() * g.dim),
                &self.theta[..],
            ),
            at.fock,
            &MoAdjoint {
                h_bar: &self.h_bar,
                lambda: ([None, None], &self.lambda),
                x: &self.x,
            },
            (&mut self.store[..], &mut self.partner[..]),
            (&mut self.d, &mut self.w),
            GradientInto {
                three_center: &mut self.three_center[..],
                w: &mut self.w_pq[..],
                exchange: None,
            },
        )?;
        let into = &mut self.densities[..];
        self.ends = passes::download(held, (&self.d, &self.w), self.ends, into)?;
        Ok(self)
    }

    /// h_PQ of the pass's densities into `h_pq`, on the host pool
    /// ([`fb_mcscf::nac::numerator`]).
    pub(super) fn h_pq(&self, g: &Given<'_>, h_pq: &mut [f64]) {
        let (shared, aux) = (g.reads.shared, g.reads.aux);
        let (d_ao, w_ao) = self.densities.split_at(g.n * g.n);
        let (w_pq, three_center) = (&self.w_pq, &self.three_center);
        shared.host_pool().install(|| {
            fb_mcscf::nac::numerator(
                (&shared.basis, aux, &shared.molecule),
                (d_ao, w_ao, w_pq, three_center),
                h_pq,
            );
        });
    }

    /// Where `out` keeps them, the pair `at_pair`'s multipliers, adjoint
    /// and densities, and its weight terms, `got`'s.
    pub(super) fn keep(
        &self,
        out: &mut Nevpt2EigenvectorResponseOutput,
        at_pair: usize,
        got: &QdLagrangian<()>,
    ) {
        let multipliers = [
            &self.h_zo[..],
            &self.h_zc[..],
            &self.zc[..],
            &self.pairs[..],
            &self.theta[..],
        ];
        let adjoint = [
            &self.h_bar[..],
            &self.lambda[..],
            &self.x[..],
            &self.densities[..],
        ];
        out.keep(
            at_pair,
            multipliers,
            adjoint,
            [&self.three_center, &self.w_pq],
        );
        out.keep_weights(at_pair, [&got.mix, &got.a, &got.p]);
    }
}
