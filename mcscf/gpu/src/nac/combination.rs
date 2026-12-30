//! Assembles a combination of couplings in the parent's tenants: its right-hand side with
//! the basis-motion matrix, and its one Z-vector.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_recipes::einsum::{Block, permute};

use super::{
    Combination, GPU0, Tenants, density_gradient, motion_matrix, pair_coefficients,
    transition_gradient,
};
use crate::fock::{self, Matrices};
use crate::home;
use crate::relaxed_hessian::RelaxedHessian;
#[cfg(doc)]
use crate::zvector::BlockTenants;
use crate::zvector::{Lambda, rotating_pairs};

impl Tenants<'_> {
    /// The right-hand side over the packed pairs, on gpu0, after
    /// [`Self::combination_rhs`] or [`Self::combination`].
    #[must_use]
    pub fn rhs(&self) -> Part<'_, f64> {
        part(&self.packed[1], 0, self.count)
    }

    /// A combination of couplings' orbital right-hand side at T `t` and D^X
    /// `d_x` (the module's "A combination of couplings"), unsolved, and its
    /// pair coefficients P: P by [`pair_coefficients`] at the roots'
    /// `energies`; at a nonzero P the pairs' symmetrized transition RDMs
    /// (`fb_ci::rdm::trans_rdm12`) folded, `Σ_{M<N} 2 P_MN (γ^(MN),
    /// Γ^(MN))`, then [`fock::build`] there and [`transition_gradient`] of
    /// its g and F^I, else zeros; with D^X, [`density_gradient`] over that,
    /// into the tenants ([`Self::rhs`]), already over the gaps; and the
    /// basis-motion matrix by [`motion_matrix`] into `motion`. Both are
    /// linear in (T, D^X).
    ///
    /// The point is [`fock::build`]'s: the core Hamiltonian `h` (`n_ao²`),
    /// the orbitals `c` (`n_ao × n_mo`), the active space's `integrals` and
    /// `e_core` at them. The `roots` are side by side in the full layout
    /// over `sets`, T is `n_roots²` column-major as [`pair_coefficients`]
    /// takes it, D^X `n_mo²` as [`density_gradient`] takes it.
    ///
    /// # Errors
    /// [`pair_coefficients`]' `InvalidConfig` and `Numerical`, before
    /// anything is enqueued; [`fock::build`]'s, a launch's, an enqueue's or
    /// a gemm's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host
    /// end with it; [`fock::build`]'s.
    #[debug_requires(
        eq!(energies.len(), self.roots.0) && eq!(roots.len(), self.roots.0 * self.roots.1),
        "the tenants are laid out for the roots, an energy and a vector a root"
    )]
    #[debug_requires(
        eq!(n_mo, self.shape.1) && eq!((n_core, n_act), (self.shape.2, self.shape.3))
            && eq!(c.len(), self.shape.0 * n_mo),
        "the orbitals are the layout's, C n_ao × n_mo"
    )]
    #[debug_requires(
        d_x.as_ref().is_none_or(|d| d.len() == n_mo * n_mo),
        "D^X is n_mo × n_mo"
    )]
    #[debug_requires(eq!(motion.len(), self.shape.0 * self.shape.0), "the matrix is n_ao²")]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "the roots over their strings beside their energies, spelled out once"
    )]
    #[track_caller]
    pub fn combination_rhs(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (h, c, n_mo): (Part<'_, f64>, Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (e_core, integrals): (f64, &ActiveSpaceInto<'_>),
        ((sets, roots), energies): (
            ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
            &[f64],
        ),
        (t, d_x): (&[f64], Option<Part<'_, f64>>),
        motion: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Vec<f64>> {
        let (n_ao, count) = (self.shape.0, self.count);
        let (m, a) = (n_mo, n_act);
        #[expect(
            clippy::disallowed_macros,
            reason = "P is n_roots² doubles, the caller's to keep for the functional"
        )]
        let mut pairs = vec![0.0; t.len()];
        pair_coefficients(t, energies, &mut pairs)?;
        let point = Point {
            manager,
            dims,
            basis,
            h,
            c,
            n_mo: m,
            n_core,
            n_act: a,
            e_core,
            integrals,
        };

        // Σ P_rs g^(rs) into the first packed vector.
        let gpu = held.gpu(GPU0);
        if pairs.iter().all(|&p| p == 0.0) {
            gpu.stream()
                .zero(&mut part_mut(&mut self.packed[0], 0, count))?;
        } else {
            self.fold(gpu, &Roots { sets, roots }, &pairs, a)?;
            self.fold_gradient(held, &point)?;
        }

        // The right-hand side: D^X's response added, or the fold's alone.
        let gpu = held.gpu(GPU0);
        self.response(gpu, &point, d_x)?;

        motion_matrix(
            gpu,
            sets,
            (&roots, t),
            d_x,
            (&c, n_ao, (n_core, a)),
            &mut self.motion_scratch,
            motion,
        )?;
        Ok(pairs)
    }

    /// A combination of couplings at T `t` and D^X `d_x` (the module's "A
    /// combination of couplings"), up to its derivative pass:
    /// [`Self::combination_rhs`], then the one Z-vector of that orbital
    /// right-hand side, with no CI and no rotation rows, by
    /// [`BlockTenants::solve`] on `relaxed`, H̃ at the state average's
    /// weights, `diagonal` H's diagonal over the pairs, to `tolerance`,
    /// the caller's and already over the gaps (P carries them).
    ///
    /// The point, the roots, T, D^X and `motion` are
    /// [`Self::combination_rhs`]'s. Z goes into `z_o` (the packed pairs), z
    /// into `z_c` (every root's, the full layout) and Θ into `theta`, every
    /// pair r < s, zero at a pair of equal weights, as
    /// [`crate::gradient::Tenants::combination`] takes them; the right-hand
    /// side stays in the tenants ([`Self::rhs`]).
    ///
    /// # Errors
    /// [`Self::combination_rhs`]'s; `Numerical` for a Z-vector whose
    /// unreduced residual is past `tolerance`; [`BlockTenants::solve`]'s,
    /// an enqueue's or a read's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host
    /// end with it; [`Self::combination_rhs`]'s and [`BlockTenants::solve`]'s.
    #[debug_requires(
        eq!(energies.len(), self.roots.0)
            && eq!(relaxed.weights.len(), self.roots.0)
            && eq!(roots.len(), self.roots.0 * self.roots.1),
        "the tenants are laid out for the state average's roots, an energy and a vector a root"
    )]
    #[debug_requires(
        eq!(n_mo, self.shape.1) && eq!((n_core, n_act), (self.shape.2, self.shape.3))
            && eq!(c.len(), self.shape.0 * n_mo),
        "the orbitals are the layout's, C n_ao × n_mo"
    )]
    #[debug_requires(
        d_x.as_ref().is_none_or(|d| d.len() == n_mo * n_mo),
        "D^X is n_mo × n_mo"
    )]
    #[debug_requires(eq!(diagonal.len(), self.count), "diag(H) is over the packed pairs")]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(z_o.len(), self.count)
            && eq!(z_c.len(), self.roots.0 * self.roots.1)
            && eq!(theta.len(), self.roots.0 * (self.roots.0 - 1) / 2)
            && eq!(motion.len(), self.shape.0 * self.shape.0),
        "Z over the pairs, z every root's, Θ a pair each and the matrix n_ao²"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "fock::build's point, the roots, T and D^X, the solve and the results"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "the roots over their strings beside their energies, spelled out once"
    )]
    #[track_caller]
    pub fn combination(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (h, c, n_mo): (Part<'_, f64>, Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (e_core, integrals): (f64, &ActiveSpaceInto<'_>),
        ((sets, roots), energies): (
            ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
            &[f64],
        ),
        (t, d_x): (&[f64], Option<Part<'_, f64>>),
        (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
        (z_o, z_c, theta): (
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
            &mut [f64],
        ),
        motion: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Combination> {
        let pairs = self.combination_rhs(
            manager,
            (dims, basis),
            held,
            (h, c, n_mo),
            (n_core, n_act),
            (e_core, integrals),
            ((sets, roots), energies),
            (t, d_x),
            motion,
        )?;
        let (n_roots, dim) = self.roots;
        let (count, rows) = (self.count, n_roots * dim);
        let rhs = &self.packed[1];
        let gpu = held.gpu(GPU0);

        // The one Z-vector: the orbital rows, no CI and no rotation rows.
        let rotations = rotating_pairs(relaxed.weights).filter(|&r| r).count();
        let (b_o, rest) = self.work.split_at_mut(count);
        let (b_c, rest) = rest.split_at_mut(rows);
        let (b_theta, rest) = rest.split_at_mut(rotations);
        let (l_o, rest) = rest.split_at_mut(count);
        let (l_c, rest) = rest.split_at_mut(rows);
        let l_theta = &mut rest[..rotations];
        let end = home(&mut self.end, "nac combination's");
        let end = turn_read!(gpu.stream().download(end, &part(rhs, 0, count))?)?;
        b_o.copy_from_slice(&end[..count]);
        self.end = Some(end);
        b_c.fill(0.0);
        b_theta.fill(0.0);
        let (mut products, mut residuals) = ([0], [0.0]);
        self.block.solve(
            held,
            relaxed,
            (b_o, b_c, b_theta),
            diagonal,
            tolerance,
            None,
            None,
            &mut Lambda {
                orbital: l_o,
                ci: l_c,
                theta: l_theta,
                products: &mut products,
                residuals: &mut residuals,
            },
        )?;
        let residual = residuals[0];
        if residual.is_nan() || residual > tolerance {
            return Err(Error::numerical(format!(
                "mcscf nac: a combination's Z-vector has an unreduced residual of {residual:.3e} \
                 after {} products, above its tolerance {tolerance:e}",
                products[0]
            )));
        }
        let gpu = held.gpu(GPU0);
        for (from, into) in [
            (&*l_o, &mut part_mut(z_o, 0, count)),
            (&*l_c, &mut part_mut(z_c, 0, rows)),
        ] {
            let mut end = home(&mut self.end, "nac combination's");
            end[..from.len()].copy_from_slice(from);
            self.end = Some(turn_read!(gpu.stream().upload(into, end)?)?);
        }
        let mut rotating = l_theta.iter();
        for (to, rotates) in theta.iter_mut().zip(rotating_pairs(relaxed.weights)) {
            *to = match rotates {
                true => *rotating.next().unwrap_or(&0.0),
                false => 0.0,
            };
        }
        Ok(Combination {
            pairs,
            residual,
            products: products[0],
        })
    }
}

/// [`fock::build`]'s point as [`Tenants::combination_rhs`] takes it: the manager and its bases,
/// the core Hamiltonian, the orbitals and their spaces, and the active space's integrals.
struct Point<'p> {
    manager: &'p EriManager,
    dims: &'p EriDims,
    basis: &'p BasisSet,
    h: Part<'p, f64>,
    c: Part<'p, f64>,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    e_core: f64,
    integrals: &'p ActiveSpaceInto<'p>,
}

/// The roots side by side in the full layout, over their string sets.
struct Roots<'r> {
    sets: (&'r DeviceStringSet<'r>, &'r DeviceStringSet<'r>),
    roots: Part<'r, f64>,
}

impl Tenants<'_> {
    /// Folds the pairs' symmetrized transition RDMs at P `pairs` into the first γ and Γ.
    ///
    /// It is `Σ_{M<N} 2 P_MN (γ^(MN), Γ^(MN))` over `a` active orbitals, a pair of zero P
    /// skipped.
    fn fold(&mut self, gpu: &GpuResources, of: &Roots<'_>, pairs: &[f64], a: usize) -> Status {
        let &Roots { sets, roots } = of;
        let (n_roots, dim) = self.roots;
        let [gamma, gamma2, one, one2] = &mut self.rdms;
        gpu.stream().zero(&mut part_mut(gamma, 0, a * a))?;
        gpu.stream().zero(&mut part_mut(gamma2, 0, a.pow(4)))?;
        let (square, quartic) = (Block::whole(&[a * a]), Block::whole(&[a.pow(4)]));
        for low in 0..n_roots {
            for high in low + 1..n_roots {
                let p = pairs[low + n_roots * high];
                if p == 0.0 {
                    continue;
                }
                rdm::trans_rdm12(
                    gpu,
                    sets,
                    CiLayout::Full,
                    &part(&roots, low * dim, dim),
                    &part(&roots, high * dim, dim),
                    &mut part_mut(one, 0, a * a),
                    &mut part_mut(one2, 0, a.pow(4)),
                    &mut self.rdm_scratch,
                )?;
                // P is symmetric and so are the transition RDMs: the
                // pair and its transpose, 2 P_MN.
                permute(
                    gpu,
                    2.0 * p,
                    (&part(one, 0, a * a), &square),
                    1.0,
                    (&mut part_mut(gamma, 0, a * a), &square),
                )?;
                permute(
                    gpu,
                    2.0 * p,
                    (&part(one2, 0, a.pow(4)), &quartic),
                    1.0,
                    (&mut part_mut(gamma2, 0, a.pow(4)), &quartic),
                )?;
            }
        }
        Ok(())
    }

    /// Writes Σ P_rs g^(rs) into the first packed vector: [`fock::build`] at the fold's γ and
    /// Γ, then [`transition_gradient`] of its g and F^I.
    #[track_caller]
    fn fold_gradient(&mut self, held: &mut Held<'_>, point: &Point<'_>) -> Status {
        let &Point {
            manager,
            dims,
            basis,
            h,
            c,
            n_mo: m,
            n_core,
            n_act: a,
            e_core,
            integrals,
        } = point;
        let count = self.count;
        let [gamma, gamma2, _, _] = &mut self.rdms;
        let [g, _, _] = &mut self.packed;
        let [inactive, active, generalized, gradient] = &mut self.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let end = home(&mut self.end, "nac combination's");
        let (_, end) = fock::build(
            manager,
            (dims, basis),
            held,
            (h, c, m),
            (n_core, a),
            (e_core, integrals),
            (part(gamma, 0, a * a), part(gamma2, 0, a.pow(4))),
            (&mut self.fock_scratch, end),
            &mut matrices,
        )?;
        self.end = Some(end);
        transition_gradient(
            held.gpu(GPU0),
            (m, n_core),
            &part(&matrices.inactive, 0, m * m),
            &part(&matrices.gradient, 0, count),
            &mut part_mut(g, 0, count),
        )?;
        Ok(())
    }

    /// Writes the right-hand side from the first packed vector: D^X's response added by
    /// [`density_gradient`], or the fold's alone.
    fn response(
        &mut self,
        gpu: &GpuResources,
        point: &Point<'_>,
        d_x: Option<Part<'_, f64>>,
    ) -> Status {
        let (m, n_core, a) = (point.n_mo, point.n_core, point.n_act);
        let count = self.count;
        let [g, rhs, diff] = &mut self.packed;
        match &d_x {
            Some(d) => density_gradient(
                gpu,
                (m, n_core, a),
                d,
                &part(g, 0, count),
                diff,
                &mut part_mut(rhs, 0, count),
            )?,
            None => gpu
                .stream()
                .copy_device(&mut part_mut(rhs, 0, count), &part(g, 0, count))?,
        }
        Ok(())
    }
}
