//! Holds the stages of the W form's rest behind [`Tenants::rest`]: the
//! orbital source, z^c and Φ^SA, the dynamic weights' terms, the right-hand
//! sides' rows, the Z-vector and the gate.
//!
//! The entry carves the right-hand sides from the tenants' work, so the
//! stages from the carve to the solve are [`Beside`]'s, over the tenants'
//! other fields; the ones before it and the gate after it are
//! [`Tenants`]' own.

use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSliceMut, GpuResources, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::{BlockTenants, Dynamic, Lambda};
use fb_mcscf::{coupled, home};

use super::super::gate::{Over, Source, refuse};
use super::super::{Adjoints, GPU0, Gate, Tenants, log_zvector};
use crate::nevpt2::adjoint::{BRead, Functional, orbital_source};
use crate::nevpt2::zc;

/// The manager's call and the point the rest is taken at: the orbitals,
/// the core Hamiltonian and Cᵀ h C on gpu0, and the states' string sets,
/// vectors, weights and energies.
#[derive(Clone, Copy)]
pub(super) struct Point<'p> {
    pub(super) manager: &'p EriManager,
    pub(super) dims: &'p EriDims,
    pub(super) basis: &'p BasisSet,
    pub(super) c: Part<'p, f64>,
    pub(super) h_ao: Part<'p, f64>,
    pub(super) h_mo: Part<'p, f64>,
    pub(super) strings: (&'p DeviceStringSet<'p>, &'p DeviceStringSet<'p>),
    pub(super) roots: Part<'p, f64>,
    pub(super) weights: &'p [f64],
    pub(super) energies: &'p [f64],
}

/// The multipliers the rest writes: Z, z, Θ and ζ.
pub(super) struct Solved<'o> {
    pub(super) z_o: &'o mut [f64],
    pub(super) z_c: &'o mut [f64],
    pub(super) theta: &'o mut [f64],
    pub(super) zeta: &'o mut [f64],
}

/// The Z-vector's solve: H̃, diag(H) over the pairs, the tolerance, the
/// dynamic weights' term and the start.
pub(super) struct Response<'r, 'h, 'i, 'd> {
    pub(super) relaxed: &'r mut RelaxedHessian<'h, 'i>,
    pub(super) diagonal: &'r [f64],
    pub(super) tolerance: f64,
    pub(super) dynamic: Option<&'r Dynamic<'d>>,
    pub(super) start: Option<(&'r [f64], &'r [f64], &'r [f64])>,
}

/// The Z-vector's right-hand sides: the orbital, CI and rotation rows.
pub(super) struct Rows<'r> {
    pub(super) orbital: &'r [f64],
    pub(super) ci: &'r [f64],
    pub(super) theta: &'r [f64],
}

/// The tenants' fields the right-hand sides and the solve take beside the
/// work those are carved from ([`Tenants::beside`]).
pub(super) struct Beside<'t, 'a> {
    pub(super) f: Functional,
    pub(super) dim: usize,
    pub(super) count: usize,
    pub(super) without_q_and_u: bool,
    pub(super) host: &'t mut Option<PinnedScratch<'a, f64>>,
    pub(super) y: &'t DeviceScratch<'a, f64>,
    pub(super) a: &'t DeviceScratch<'a, f64>,
    pub(super) packed: &'t mut DeviceScratch<'a, f64>,
    pub(super) gate: &'t mut Option<Gate<'a>>,
    pub(super) scratch: &'t mut DeviceScratch<'a, f64>,
    pub(super) block: &'t mut BlockTenants<'a>,
    pub(super) coupled: &'t mut Option<(coupled::Tenants<'a>, DeviceScratch<'a, f64>)>,
}

/// The dynamic weights' terms (the module's "Dynamic weights"): W′, none at
/// fixed weights, p, q = W′ᵀ p and the explicit mix ρ + q.
pub(super) struct WeightTerms {
    pub(super) jacobian: Option<Vec<f64>>,
    pub(super) p: Vec<f64>,
    pub(super) q: Vec<f64>,
    pub(super) explicit: Vec<f64>,
}

impl WeightTerms {
    /// The terms at `dynamic`'s W′ from the roots' overlaps with ȳ `before`
    /// and after (`along`) y^c joined it, E\[W\]'s `weight_bars` and the
    /// mix ρ; q zero for the control (`without`).
    pub(super) fn taken(
        dynamic: Option<&Dynamic<'_>>,
        point: &Point<'_>,
        before: &[f64],
        along: &[f64],
        weight_bars: &[f64],
        mix: &[f64],
        without: bool,
    ) -> Self {
        let (weights, energies, n) = (point.weights, point.energies, point.weights.len());
        let jacobian = dynamic.map(|d| d.weights.0.jacobian(energies));
        let mut terms = Self {
            jacobian,
            p: Vec::new(),
            q: Vec::new(),
            explicit: Vec::new(),
        };
        let p: Vec<f64> = before
            .iter()
            .step_by(n + 1)
            .enumerate()
            .map(|(r, before)| {
                let phi_r = (along[r + n * r] - before) / (2.0 * weights[r]);
                weight_bars[r] + phi_r
            })
            .collect();
        let mut q = terms.transposed(n, &p);
        if without {
            q.fill(0.0);
        }
        let explicit: Vec<f64> = mix.iter().zip(&q).map(|(m, q)| m + q).collect();
        (terms.p, terms.q, terms.explicit) = (p, q, explicit);
        terms
    }

    /// W′ᵀ v over the `n` roots, zero at fixed weights.
    pub(super) fn transposed(&self, n: usize, v: &[f64]) -> Vec<f64> {
        let jacobian = &self.jacobian;
        (0..n)
            .map(|s_| {
                jacobian.as_ref().map_or(0.0, |w_prime| {
                    (0..n).map(|r| w_prime[r + n * s_] * v[r]).sum()
                })
            })
            .collect()
    }

    /// u = W′ᵀ a, zero for the control (`without`), and the mix ρ + q + u.
    pub(super) fn mixed(&self, a: &[f64], mix: &[f64], without: bool) -> (Vec<f64>, Vec<f64>) {
        let (n, q) = (mix.len(), &self.q);
        let mut u = self.transposed(n, a);
        if without {
            u.fill(0.0);
        }
        let mix: Vec<f64> = (0..n).map(|r| mix[r] + q[r] + u[r]).collect();
        (u, mix)
    }
}

impl<'a> Tenants<'a> {
    /// X and A of the sums so far ([`orbital_source`]), X into the sums' and A
    /// into the tenants'.
    #[track_caller]
    pub(super) fn source<H: DeviceSliceMut<f64>, X: DeviceSliceMut<f64>>(
        &mut self,
        point: &Point<'_>,
        held: &mut Held<'_>,
        sums: &mut Adjoints<'_, '_, H, X>,
    ) -> Result<()> {
        let f = self.f;
        let mm = f.n_mo() * f.n_mo();
        let Point {
            manager,
            dims,
            basis,
            c,
            h_mo,
            ..
        } = *point;
        let Adjoints { h_bar, lambda, x } = sums;
        let source_scope = scope!("orbital source");
        orbital_source(
            manager,
            (dims, basis),
            held,
            &f,
            c,
            (h_mo, part(*h_bar, 0, mm), lambda.read()),
            (&mut part_mut(*x, 0, mm), &mut self.a),
            &mut self.host,
            &mut self.scratch,
        )?;
        drop(source_scope);
        Ok(())
    }

    /// z^c over the tenants' A and `epsilon`, into `inactive` and up into the
    /// tenants' z, and with `dynamic` weights E\[W\]'s own c_r · ȳ_r at seed
    /// `seed`, before y^c joins ȳ.
    #[track_caller]
    pub(super) fn qd_inactive(
        &mut self,
        held: &mut Held<'_>,
        epsilon: &[f64],
        inactive: &mut [f64],
        roots: &Part<'_, f64>,
        seed: usize,
        dynamic: Option<&Dynamic<'_>>,
    ) -> Result<(zc::Multipliers, Vec<f64>)> {
        let f = self.f;
        let mm = f.n_mo() * f.n_mo();
        let zc_scope = scope!("z^c");
        let stream = held.gpu(GPU0).stream();
        let end = home(&mut self.host, "nevpt2 QD Lagrangian's");
        let mut end = turn_read!(stream.download(end, &part(&self.a, 0, mm))?)?;
        let multipliers = zc::multipliers(&f, &end[..mm], epsilon, inactive)?;
        end[..mm].copy_from_slice(inactive);
        self.host = Some(turn_read!(stream.upload(&mut self.z, end)?)?);
        // With dynamic weights, E[W]'s own c_r · ȳ_r, before y^c joins ȳ.
        let before = match dynamic {
            Some(_) => self.overlaps(held, roots, seed)?,
            None => Vec::new(),
        };
        drop(zc_scope);
        Ok((multipliers, before))
    }

    /// Φ^SA backwards at the weights ([`zc::adjoint_batched`]), added onto the
    /// sums' h̄ and Λ and seed `seed`'s ȳ: Φ.
    #[track_caller]
    pub(super) fn qd_phi<H: DeviceSliceMut<f64>, X>(
        &mut self,
        gpu: &GpuResources,
        point: &Point<'_>,
        b_mo: BRead<'_, '_, PinnedScratch<'a, f64>>,
        seed: usize,
        sums: &mut Adjoints<'_, '_, H, X>,
    ) -> Result<f64> {
        let f = self.f;
        let (mm, len) = (f.n_mo() * f.n_mo(), point.weights.len() * self.dim);
        let y_at = seed * len;
        let Point {
            h_mo,
            strings,
            weights,
            roots,
            ..
        } = *point;
        let (h_bar, lambda) = (&mut *sums.h_bar, &mut sums.lambda);
        let zc_adjoint = scope!("z^c adjoint");
        let phi = zc::adjoint_batched(
            gpu,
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
        Ok(phi)
    }

    /// The tenants taken apart at the carve of the right-hand sides: the
    /// fields the stages after it take, and the work the rows are carved from.
    pub(super) fn beside(&mut self) -> (Beside<'_, 'a>, &mut PinnedScratch<'a, f64>) {
        let beside = Beside {
            f: self.f,
            dim: self.dim,
            count: self.count,
            without_q_and_u: self.without_q_and_u,
            host: &mut self.host,
            y: &self.y,
            a: &self.a,
            packed: &mut self.packed,
            gate: &mut self.gate,
            scratch: &mut self.scratch,
            block: &mut self.block,
            coupled: &mut self.coupled,
        };
        (beside, &mut self.work)
    }

    /// Step 7, the gate on the summed A at `mix`'s and ζ's RDMs: its six
    /// blocks, refused past the bar but for the control; zeros, and a
    /// warning once, for a `folded` solve.
    #[track_caller]
    pub(super) fn qd_gate(
        &mut self,
        point: &Point<'_>,
        held: &mut Held<'_>,
        mix: &[f64],
        omega: f64,
        solved: &Solved<'_>,
        folded: bool,
    ) -> Result<[f64; 6]> {
        let (f, dim) = (self.f, self.dim);
        let mm = f.n_mo() * f.n_mo();
        let Point {
            manager,
            dims,
            basis,
            c,
            h_ao,
            strings,
            roots,
            weights,
            ..
        } = *point;
        let (z_o, z_c): (&[f64], &[f64]) = (solved.z_o, solved.z_c);
        let (theta, zeta): (&[f64], &[f64]) = (solved.theta, solved.zeta);
        if folded && self.gated && !self.folded {
            log::warn!(
                "nevpt2 QD Lagrangian: a folded solve's multipliers are not its Lagrangian's: \
                 its symmetry gate is skipped, its six blocks reported as zeros"
            );
            self.folded = true;
        }
        let gate_scope = scope!("gate");
        let worst = match (self.gated && !folded, self.gate.as_mut()) {
            (true, Some(gate)) => gate.residues(
                super::super::gate::GatePoint {
                    manager,
                    dims,
                    basis,
                    held,
                    f: &f,
                    c,
                    h_ao,
                    strings,
                    room: &mut self.scratch,
                },
                &Over {
                    roots,
                    dim,
                    weights,
                    mix,
                    omega,
                    zeta,
                    theta,
                },
                Source::Device(part(&self.a, 0, mm)),
                z_o,
                z_c,
            )?,
            _ => [0.0; 6],
        };
        drop(gate_scope);
        // The control's Lagrangian is not stationary: its gate is reported.
        let asymmetry = match self.without_q_and_u {
            true => worst,
            false => refuse(&worst)?,
        };
        Ok(asymmetry)
    }
}

impl Beside<'_, '_> {
    /// Step 5's CI rows, b_c,r = ȳ_r − Σ_s (c_s · ȳ_r) c_s over seed `seed`'s
    /// ȳ, into `b_c`: ȳ's largest element, before the projection.
    #[track_caller]
    pub(super) fn ci_rows(
        &mut self,
        gpu: &GpuResources,
        roots: &Part<'_, f64>,
        seed: usize,
        along: &[f64],
        b_c: &mut [f64],
    ) -> Result<f64> {
        let (dim, len) = (self.dim, b_c.len());
        let (n, y_at) = (len / dim, seed * len);
        let stream = gpu.stream();
        let end = home(self.host, "nevpt2 QD Lagrangian's");
        let end = turn_read!(stream.download(end, &part(self.y, y_at, len))?)?;
        b_c.copy_from_slice(&end[..len]);
        let scale = fb_core::primitives::max_abs(b_c);
        let end = turn_read!(stream.download(end, roots)?)?;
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
        *self.host = Some(end);
        Ok(scale)
    }

    /// b_o's Fock part at the explicit mix's and ζ's RDMs, into `b_o`
    /// ([`Gate::rho_gradient`]).
    #[track_caller]
    pub(super) fn fock_rows(
        &mut self,
        point: &Point<'_>,
        held: &mut Held<'_>,
        explicit: &[f64],
        omega: f64,
        zeta: &[f64],
        b_o: &mut [f64],
    ) -> Result<()> {
        let (f, dim) = (self.f, self.dim);
        let Point {
            manager,
            dims,
            basis,
            c,
            h_ao,
            strings,
            roots,
            weights,
            ..
        } = *point;
        let gate = (self.gate.as_mut()).expect("the tenants are the QD layout, Spans::qd's");
        gate.rho_gradient(
            super::super::gate::GatePoint {
                manager,
                dims,
                basis,
                held,
                f: &f,
                c,
                h_ao,
                strings,
                room: self.scratch,
            },
            &Over {
                roots,
                dim,
                weights,
                mix: explicit,
                omega,
                zeta,
                theta: &[],
            },
            b_o,
        )
    }

    /// pack(A) added onto `b_o`, and with `extra`'s (e, s) the folded
    /// solve's s e.
    #[track_caller]
    pub(super) fn packed_rows(
        &mut self,
        gpu: &GpuResources,
        b_o: &mut [f64],
        extra: Option<(&[f64], f64)>,
    ) -> Result<()> {
        let (f, count) = (self.f, self.count);
        let (m, nc) = (f.n_mo(), f.frozen + f.counts.core);
        Pairs::new(m, nc, f.counts.act)?.pack(gpu, self.a, self.packed)?;
        let end = home(self.host, "nevpt2 QD Lagrangian's");
        let end = turn_read!(gpu.stream().download(end, &part(self.packed, 0, count))?)?;
        for (b, a) in b_o.iter_mut().zip(&end[..count]) {
            *b += a;
        }
        *self.host = Some(end);
        if let Some((extra, scale)) = extra {
            for (b, e) in b_o.iter_mut().zip(extra) {
                *b += scale * e;
            }
        }
        Ok(())
    }

    /// Step 6, the Z-vector at one column into `solved`, by the transposed,
    /// the coupled or the block solve: its products and its unreduced
    /// residual, refused past the tolerance.
    #[track_caller]
    pub(super) fn zvector(
        &mut self,
        held: &mut Held<'_>,
        response: Response<'_, '_, '_, '_>,
        rows: &Rows<'_>,
        point: &Point<'_>,
        solved: &mut Solved<'_>,
    ) -> Result<(usize, f64)> {
        let dim = self.dim;
        let Point {
            roots, energies, ..
        } = *point;
        let Response {
            relaxed,
            diagonal,
            tolerance,
            dynamic,
            start,
        } = response;
        let solve_scope = scope!("Z-vector");
        let before = relaxed.counts();
        let (mut products, mut residuals) = ([0], [0.0]);
        let mut into = Lambda {
            orbital: &mut *solved.z_o,
            ci: &mut *solved.z_c,
            theta: &mut *solved.theta,
            products: &mut products,
            residuals: &mut residuals,
        };
        let rhs = (rows.orbital, rows.ci, rows.theta);
        // The control solves the fixed-weight system: W′ = 0 drops the
        // weights' term from H̃.
        match (
            dynamic.filter(|_| !self.without_q_and_u),
            &mut *self.coupled,
        ) {
            (Some(d), _) => self
                .block
                .solve_transposed(held, relaxed, rhs, diagonal, tolerance, d, start, &mut into)?,
            (None, Some((solve, h0))) => {
                // diag(H₀) over the full layout, the CI rows' preconditioner.
                let gpu = held.gpu(GPU0);
                relaxed.ci_diagonal(gpu, &mut part_mut(h0, 0, dim))?;
                let end = home(self.host, "nevpt2 QD Lagrangian's");
                let end = turn_read!(gpu.stream().download(end, &part(h0, 0, dim))?)?;
                let ci_diagonal = end[..dim].to_vec();
                *self.host = Some(end);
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
        Ok((products[0], residual))
    }
}
