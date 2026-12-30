//! Writes the stacks of one-electron perturbations, a field's components
//! among them.
//!
//! **A field is a perturbation too.** [`Tenants::field`] takes one-electron
//! perturbations in the MO basis, a field component's `h^F = Cᵀ r_c C`
//! (`docs/casscf_hessian.md`, "The dipole derivative"), and writes the
//! same [`Stacks`] by the same host assembly at F^I = h^F, F^A = A = 0,
//! τ = 0 and no two-electron part: no manager pass and no derivative
//! integral, one sigma a perturbation.

use contracts::debug_requires;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Status;
use fb_core::{eq, le};
use fb_core_gpu::device::{DeviceSlice, GpuResources};

use super::assembly::{
    Focks, Operator, Orbitals, Perturbed, Reference, Rows, SigmaTenants, assemble, respond,
};
use super::device::{host, read};
use super::{Point, Stacks, Tenants};
use crate::orbital_pairs::Pairs;
use crate::zvector::rotating_pairs;

impl Tenants<'_> {
    /// F^\[F\] and the right-hand sides (the module's table) for one-electron
    /// perturbations at `point`, into `out`: `h1` is each perturbation's
    /// `h^F` in the MO basis, `n_mo²` a perturbation (`(p, q)` at
    /// `p + n_mo q`, symmetric), `k = h1.len() / n_mo²` of them in order, and
    /// `out` holds `k` of each block, the perturbation's index in place of
    /// a coordinate's. For a field component c, `h^F = −Cᵀ μ_c C = Cᵀ r_c C`
    /// (`docs/casscf_hessian.md`, "The dipole derivative"), the caller's
    /// transform of the dipole integrals.
    ///
    /// The perturbation is [`Self::run`]'s at the integrals `(h^F, 0)` with
    /// no connection: F^I = F̃^I = h̃ = h^F, F^A = A = 0, τ = 0 and
    /// (tu|vw)~ = 0, so F^\[F\] = F̃ (core columns `2 h^F`, active `h^F γ`),
    /// and the orbital, CI and Θ rows and H̃^F come from the same host
    /// assembly as a coordinate's, so the CP block solve takes them
    /// unchanged. H̃^F's diagonal is each root's E_r^(F) = Σ γ_r h^F plus
    /// its core's `2 Σ_i h^F_ii`, minus its electrons' dipole for a field;
    /// its off-diagonal is the pair's coupling at h^F, minus their
    /// transition dipole. No manager pass, no derivative integral: two
    /// reads of the point, then one sigma a perturbation on gpu0's stream.
    ///
    /// # Errors
    /// An enqueue's and a read's failure.
    ///
    /// # Panics
    /// If a host end is not home: an earlier read failed.
    #[debug_requires(
        le!(1, self.shape.a) && le!(self.shape.nc + self.shape.a, self.shape.m),
        "n_act at least 1, the core and the active space within the n_mo orbitals"
    )]
    #[debug_requires(
        le!(self.shape.m * self.shape.m, h1.len())
            && eq!(h1.len() % (self.shape.m * self.shape.m), 0),
        "h1 is one n_mo² block a perturbation, at least one"
    )]
    #[debug_requires(
        eq!(point.weights.len(), self.shape.roots)
            && eq!(point.roots.len(), self.shape.dim * self.shape.roots),
        "the roots and weights are the spans' count"
    )]
    #[debug_requires(
        eq!(out.fock.len(), h1.len())
            && eq!(
                out.rhs_ci.len() * self.shape.m * self.shape.m,
                h1.len() * self.shape.dim * self.shape.roots
            )
            && eq!(
                out.hamiltonian.len() * self.shape.m * self.shape.m,
                h1.len() * self.shape.roots * self.shape.roots
            ),
        "the stacks are the perturbations'"
    )]
    #[debug_requires(
        eq!(
            out.rhs_orbital.len() * self.shape.m * self.shape.m,
            h1.len()
                * (self.shape.nc * (self.shape.m - self.shape.nc)
                    + self.shape.a * (self.shape.m - self.shape.nc - self.shape.a))
        ) && eq!(
            out.rhs_theta.len() * self.shape.m * self.shape.m,
            h1.len() * rotating_pairs(point.weights).filter(|&p| p).count()
        ),
        "the orbital and Θ stacks are the perturbations' of the pairs and rotating pairs"
    )]
    #[track_caller]
    pub fn field(
        &mut self,
        gpu: &GpuResources,
        (sigma, sets): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
        h1: &[f64],
        point: &Point<'_>,
        out: &mut Stacks<'_>,
    ) -> Status {
        let sh = self.shape;
        let (m, nc, a, dim, nr) = (sh.m, sh.nc, sh.a, sh.dim, sh.roots);
        let (m2, a2, a4) = (m * m, a * a, a.pow(4));
        let pairs = Pairs::new(m, nc, a)?;
        let count = pairs.count();
        let n_theta = rotating_pairs(point.weights).filter(|&p| p).count();
        let orbitals = Orbitals { m, nc, a };
        let (alpha, beta) = sets;
        let mut operator = Operator { sigma, alpha, beta };
        let Tenants {
            products,
            sigma_scratch,
            h_zero,
            h_io,
            h_products,
            h_work,
            ..
        } = self;
        let (gamma, roots) = (point.rdms.0, point.roots);
        read(gpu, &mut h_zero[0], &gamma, a2)?;
        read(gpu, &mut h_zero[2], &roots, dim * nr)?;
        let (g1, roots) = (host(&h_zero[0]), host(&h_zero[2]));
        // The A^F, F^A and (tu|vw)^F that are zero, and h_eff's work.
        let (zero, rest) = h_work.split_at_mut(m2.max(a4));
        let h_eff = &mut rest[..a2];
        zero.fill(0.0);
        let reference = Reference {
            point,
            roots,
            pairs: &pairs,
            orbitals,
        };
        let mut tenants = SigmaTenants {
            products,
            sigma_scratch,
            h_io,
            h_products,
            h_eff,
        };
        for x in 0..h1.len() / m2 {
            let h_f = &h1[x * m2..(x + 1) * m2];
            let fock = &mut out.fock[x * m2..(x + 1) * m2];
            let from = Focks {
                fi: h_f,
                fa: &zero[..m2],
                act: &zero[..m * a],
            };
            assemble(orbitals, &g1[..a2], from, fock);
            respond(
                gpu,
                &mut operator,
                &mut tenants,
                &reference,
                &Perturbed {
                    f_t: fock,
                    h_t: h_f,
                    fi_t: h_f,
                    eri_t: &zero[..a4],
                },
                Rows {
                    orbital: &mut out.rhs_orbital[x * count..(x + 1) * count],
                    ci: &mut out.rhs_ci[x * dim * nr..(x + 1) * dim * nr],
                    theta: &mut out.rhs_theta[x * n_theta..(x + 1) * n_theta],
                    hamiltonian: &mut out.hamiltonian[x * nr * nr..(x + 1) * nr * nr],
                },
            )?;
        }
        Ok(())
    }
}
