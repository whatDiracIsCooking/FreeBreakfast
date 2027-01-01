//! Runs the single-state Lagrangian's steps on the tenants: E_corr
//! backwards, z^c, Φ, the right-hand sides, the Z-vector and the gate.
//!
//! [`Tenants::lagrangian`] runs, on gpu0, one code path for SC and PC, the
//! class walk the caller's (SC's
//! [`class_energies_adjoint`](crate::nevpt2::sc_adjoint::class_energies_adjoint), or
//! PC's through [`crate::nevpt2::pc_adjoint`]):
//!
//! 1. **E_corr backwards**, [`sc_adjoint`](crate::nevpt2::adjoint::sc_adjoint) over the walk: h̄, Λ and y, raw,
//!    and ε.
//! 2. **A^corr**, [`orbital_source`] over E_corr's h̄ and Λ, and **z^c**,
//!    [`zc::multipliers`] of A^corr and ε.
//! 3. **Φ = ⟨z^c, f⟩ backwards**, [`zc::adjoint_batched`] at the root's weight 1,
//!    added onto E_corr's h̄, Λ and y: corr + Φ field by field.
//! 4. **X and A of E_corr + Φ**, [`orbital_source`] over the sums.
//! 5. **The right-hand sides** in the energy's rows: over the packed pairs
//!    `b_o = g + pack(A)`, g the CASSCF's own orbital gradient (below its
//!    convergence, kept), and the root's CI rows `b_c = Q (y + y^c)`,
//!    `Q = 1 − c cᵀ`; no rotation rows at one root.
//! 6. **The Z-vector**, [`BlockTenants::solve`](fb_mcscf::zvector::BlockTenants::solve) at one column on the
//!    caller's H̃ ([`RelaxedHessian`]), to `[casscf] response_tolerance`;
//!    its unreduced residual held to that tolerance. (Z, z) come back in
//!    the solve's coordinates, z unweighted in PySCF's `gen_g_hop`'s,
//!    which is what `fb_mcscf::gradient`'s Lagrangian takes.
//!
//! 7. **The gate** ([`lagrangian::Tenants::gate`]): X^L's antisymmetric part
//!    block by block, refused past 1e-8 (the module's "The symmetry gate").
//!
//! The caller's h̄, Λ and X are left the sums' (the extra MO adjoint of the
//! derivative pass, `docs/nevpt2_gradient.md`, "The derivative pass"); A and
//! y + y^c stay in the tenants ([`lagrangian::Tenants::a`],
//! [`lagrangian::Tenants::y`]).

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::home;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::Lambda;

use super::{GPU0, Lagrangian, Tenants, not_streamed, on_the_host};
use crate::functional::{LambdaAt, LambdaMo, orbital_source};
use crate::inputs::EnergyBars;
use crate::integrals::{BMo, BPieces, BRead, Streamed, StreamedBars};
#[cfg(doc)]
use crate::lagrangian;
use crate::lagrangian::gate::{GatePoint, Over, Source, refuse};
use crate::lagrangian::{Adjoints, Response, Solved, log_zvector};
use crate::nevpt2::adjoint::{
    Built, WalkOnto, WalkStage, other_target, reverse, sc_adjoint_streamed,
};
use crate::nevpt2::sc::ClassEnergies;
use crate::zc;

/// The manager's call: the manager and what its calls take beside it.
#[derive(Clone, Copy)]
struct Call<'e> {
    manager: &'e EriManager,
    dims: &'e EriDims,
    basis: &'e BasisSet,
}

/// The point on gpu0: the orbitals, the core Hamiltonian and Cᵀ h C.
#[derive(Clone, Copy)]
struct At<'p> {
    c: Part<'p, f64>,
    h_ao: Part<'p, f64>,
    h_mo: Part<'p, f64>,
}

/// The root: its string sets, its vector and the vector's parity.
struct Root<'s> {
    strings: (&'s DeviceStringSet<'s>, &'s DeviceStringSet<'s>),
    vector: Part<'s, f64>,
    parity: Parity,
}

/// What the single-state Lagrangian is taken at: the GPUs' hold, the
/// manager's call, the point, B over every orbital and the root.
struct Given<'g, 'h, 'p, 'r, 'b, 'a> {
    held: &'g mut Held<'h>,
    call: Call<'p>,
    at: At<'p>,
    b: BRead<'r, 'b, PinnedScratch<'a, f64>>,
    root: Root<'p>,
}

impl<'a> Tenants<'a> {
    /// The single-state Lagrangian (the module's steps) at the orbitals `c`
    /// (`n_ao × n_mo` column-major), the core Hamiltonian `h_ao` (`n_ao²`),
    /// `h_mo` = Cᵀ h C (`n_mo²`), all on gpu0, and `b_mo`, B over every
    /// orbital in `[p][q][Q]` ([`BMo`]: whole on gpu0, or on its host end,
    /// which the builders and z^c read a batch at a time), and the root
    /// `vector`, unit, in the full layout over `strings`, with the class
    /// walk `walk` ([`sc_adjoint`](crate::nevpt2::adjoint::sc_adjoint)'s, handed gpu0 first). `relaxed` is H̃
    /// at one root of weight 1, `gradient` the CASSCF's orbital gradient
    /// and `diagonal` H's diagonal, each over the packed pairs on the host;
    /// `tolerance` is `[casscf] response_tolerance`. The sums' h̄, Λ and X
    /// go into `h_bar` (`n_mo²`), `lambda` (`n_aux n_mo²`, B's layout) and
    /// `x` (`n_mo²`, column-major), A and y + y^c into the tenants; z^c
    /// into `inactive` (`n_mo²` column-major, symmetric, on the core–core and the
    /// virtual–virtual pairs), and the multipliers, the solve's λ_o and λ_c,
    /// into `z_o` over the packed pairs and `z_c` in the root's full layout,
    /// unweighted in `gen_g_hop`'s coordinates. The
    /// manager is the one B was transformed from, made at a least holding
    /// `EriManager::lambda_least(dims, (n_mo, n_mo))` and the gate's
    /// ([`lagrangian::Tenants::gate`]). The gate's residues come back in
    /// [`Lagrangian`].
    ///
    /// # Errors
    /// [`sc_adjoint`](crate::nevpt2::adjoint::sc_adjoint)'s, the walk's, [`orbital_source`]'s,
    /// [`zc::multipliers`]' (`Numerical` for a near-degenerate inactive
    /// pair A resolves), [`zc::adjoint_batched`]'s and [`BlockTenants::solve`]'s;
    /// `Numerical` for a Z-vector whose unreduced residual is past
    /// `tolerance`; [`lagrangian::Tenants::gate`]'s, `Numerical` naming the
    /// block past 1e-8; a read's, a pack's or an enqueue's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took the host
    /// end with it; [`sc_adjoint`](crate::nevpt2::adjoint::sc_adjoint)'s, [`orbital_source`]'s,
    /// [`BlockTenants::solve`]'s and [`lagrangian::Tenants::gate`]'s.
    #[debug_requires(
        eq!(c.len(), dims.n_ao * self.downstream.f.n_mo())
            && eq!(h_ao.len(), dims.n_ao * dims.n_ao)
            && eq!(h_mo.len(), self.downstream.f.n_mo() * self.downstream.f.n_mo())
            && eq!(Into::<BMo<'_>>::into(b_mo).len(), self.downstream.f.counts.aux * self.downstream.f.n_mo() * self.downstream.f.n_mo()),
        "C is n_ao × n_mo, h_AO n_ao², h n_mo² and B n_aux n_mo²"
    )]
    #[debug_requires(eq!(vector.len(), self.downstream.dim), "the root is the CI dimension long")]
    #[debug_requires(eq!(self.downstream.roots, 1), "the tenants are laid out for one root")]
    #[debug_requires(
        eq!(relaxed.weights.len(), 1) && relaxed.weights[0] == 1.0,
        "H̃ is one root's, at weight 1"
    )]
    #[debug_requires(
        eq!(gradient.len(), self.downstream.count) && eq!(diagonal.len(), self.downstream.count),
        "g and diag(H) are over the packed pairs"
    )]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(h_bar.len(), self.downstream.f.n_mo() * self.downstream.f.n_mo())
            && eq!(lambda.len(), self.downstream.f.counts.aux * self.downstream.f.n_mo() * self.downstream.f.n_mo())
            && eq!(x.len(), self.downstream.f.n_mo() * self.downstream.f.n_mo()),
        "h̄ and X are n_mo², Λ n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(inactive.len(), self.downstream.f.n_mo() * self.downstream.f.n_mo())
            && eq!(z_o.len(), self.downstream.count)
            && eq!(z_c.len(), self.downstream.dim),
        "z^c is n_mo², Z over the pairs and z the CI dimension"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    #[expect(
        clippy::float_cmp,
        reason = "the contract asks the literal weight 1.0 of a single root"
    )]
    pub fn lagrangian<'b>(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, b_mo): (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            impl Into<BMo<'b>> + Copy,
        ),
        (strings, (vector, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        walk: impl FnOnce(
            &GpuResources,
            &Built<'_>,
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<ClassEnergies>,
        (relaxed, gradient, diagonal, tolerance): (
            &mut RelaxedHessian<'_, '_>,
            &[f64],
            &[f64],
            f64,
        ),
        (h_bar, lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
        ),
        (inactive, z_o, z_c): (&mut [f64], &mut [f64], &mut [f64]),
    ) -> Result<Lagrangian> {
        let len = lambda.len();
        self.single(
            Given {
                held,
                call: Call {
                    manager,
                    dims,
                    basis,
                },
                at: At { c, h_ao, h_mo },
                b: BRead::Lent(b_mo.into()),
                root: Root {
                    strings,
                    vector,
                    parity,
                },
            },
            |gpu, built, _, bars, onto, host, scratch| match onto {
                WalkOnto::Whole(lambda, frozen) => {
                    walk(gpu, built, bars, (lambda, frozen), host, scratch)
                }
                WalkOnto::Bars(_) | WalkOnto::Streamed(_) => Err(other_target()),
            },
            Response {
                relaxed,
                diagonal,
                tolerance,
                dynamic: None,
                start: None,
                extra: None,
            },
            gradient,
            Adjoints {
                h_bar,
                lambda: LambdaAt::Device(part_mut(lambda, 0, len)),
                x,
            },
            Solved {
                inactive,
                z_o,
                z_c,
                theta: &mut [],
                zeta: &mut [],
            },
        )
    }

    /// [`Self::lagrangian`] with Λ on the host, never whole on gpu0, and
    /// B_cv, B_vc and B_cc never there either (`docs/nevpt2_gradient.md`,
    /// "What it holds"), over the streamed tenants ([`Spans::streamed`]'s):
    /// E_corr backwards by [`sc_adjoint_streamed`] over B's pinned host end
    /// and its resident pieces (`b`, a [`BPieces`]), the walk handed the [`Streamed`] source
    /// it reads the blocks through and the [`StreamedBars`] target, Λ
    /// into `lambda` (`n_aux n_mo²` on the host, B's layout) a run of its
    /// rows at a time; z^c's Λ^Φ added onto it a batch of aux rows at a
    /// time, each batch of B copied from B whole or the host end
    /// ([`zc::adjoint_batched`]); and [`orbital_source`] reading it a batch of columns at a time
    /// where it lies. Everything else is [`Self::lagrangian`]'s.
    ///
    /// # Errors
    /// `InvalidConfig` for tenants not the streamed layout or B whole on
    /// gpu0; [`Self::lagrangian`]'s, [`sc_adjoint_streamed`]'s in place of
    /// [`sc_adjoint`](crate::nevpt2::adjoint::sc_adjoint)'s.
    ///
    /// # Panics
    /// [`Self::lagrangian`]'s.
    #[debug_requires(
        eq!(c.len(), dims.n_ao * self.downstream.f.n_mo())
            && eq!(h_ao.len(), dims.n_ao * dims.n_ao)
            && eq!(h_mo.len(), self.downstream.f.n_mo() * self.downstream.f.n_mo()),
        "C is n_ao × n_mo, h_AO n_ao² and h n_mo²"
    )]
    #[debug_requires(eq!(vector.len(), self.downstream.dim), "the root is the CI dimension long")]
    #[debug_requires(eq!(self.downstream.roots, 1), "the tenants are laid out for one root")]
    #[debug_requires(
        eq!(relaxed.weights.len(), 1) && relaxed.weights[0] == 1.0,
        "H̃ is one root's, at weight 1"
    )]
    #[debug_requires(
        eq!(gradient.len(), self.downstream.count) && eq!(diagonal.len(), self.downstream.count),
        "g and diag(H) are over the packed pairs"
    )]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(h_bar.len(), self.downstream.f.n_mo() * self.downstream.f.n_mo())
            && eq!(lambda.len(), self.downstream.f.counts.aux * self.downstream.f.n_mo() * self.downstream.f.n_mo())
            && eq!(x.len(), self.downstream.f.n_mo() * self.downstream.f.n_mo()),
        "h̄ and X are n_mo², Λ n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(inactive.len(), self.downstream.f.n_mo() * self.downstream.f.n_mo())
            && eq!(z_o.len(), self.downstream.count)
            && eq!(z_c.len(), self.downstream.dim),
        "z^c is n_mo², Z over the pairs and z the CI dimension"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    #[expect(
        clippy::float_cmp,
        reason = "the contract asks the literal weight 1.0 of a single root"
    )]
    pub fn lagrangian_rows<'r, 'b>(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, b): (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            impl Into<BPieces<'r, 'b, PinnedScratch<'a, f64>>>,
        ),
        (strings, (vector, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        walk: impl FnOnce(
            &GpuResources,
            &Built<'_>,
            &Streamed<'_, PinnedScratch<'a, f64>>,
            &mut EnergyBars<'_>,
            &mut StreamedBars<'_, PinnedScratch<'a, f64>>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<ClassEnergies>,
        (relaxed, gradient, diagonal, tolerance): (
            &mut RelaxedHessian<'_, '_>,
            &[f64],
            &[f64],
            f64,
        ),
        (h_bar, mut lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            impl LambdaMo,
            &mut impl DeviceSliceMut<f64>,
        ),
        (inactive, z_o, z_c): (&mut [f64], &mut [f64], &mut [f64]),
    ) -> Result<Lagrangian>
    where
        'a: 'r,
    {
        if self.stage.is_none() {
            return Err(not_streamed());
        }
        self.single(
            Given {
                held,
                call: Call {
                    manager,
                    dims,
                    basis,
                },
                at: At { c, h_ao, h_mo },
                b: BRead::Owned(b.into()),
                root: Root {
                    strings,
                    vector,
                    parity,
                },
            },
            |gpu, built, source, bars, onto, host, scratch| match (onto, source) {
                (WalkOnto::Streamed(target), Some(source)) => {
                    walk(gpu, built, source, bars, target, host, scratch)
                }
                _ => Err(other_target()),
            },
            Response {
                relaxed,
                diagonal,
                tolerance,
                dynamic: None,
                start: None,
                extra: None,
            },
            gradient,
            Adjoints {
                h_bar,
                lambda: lambda.at(),
                x,
            },
            Solved {
                inactive,
                z_o,
                z_c,
                theta: &mut [],
                zeta: &mut [],
            },
        )
    }

    /// [`Self::lagrangian`]'s and [`Self::lagrangian_rows`]' body.
    #[track_caller]
    fn single<H: DeviceSliceMut<f64>, X: DeviceSliceMut<f64>>(
        &mut self,
        given: Given<'_, '_, '_, '_, '_, 'a>,
        walk: impl FnOnce(
            &GpuResources,
            &Built<'_>,
            Option<&Streamed<'_, PinnedScratch<'a, f64>>>,
            &mut EnergyBars<'_>,
            WalkOnto<'_, '_, PinnedScratch<'a, f64>>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<ClassEnergies>,
        response: Response<'_, '_, '_, '_>,
        gradient: &[f64],
        mut sums: Adjoints<'_, H, LambdaAt<'_>, X>,
        solved: Solved<'_>,
    ) -> Result<Lagrangian> {
        let Given {
            held,
            call,
            at,
            mut b,
            root,
        } = given;
        let (manager, dims, basis) = (call.manager, call.dims, call.basis);
        let (c, h_mo, vector) = (at.c, at.h_mo, root.vector);
        let (relaxed, diagonal, tolerance) =
            (response.relaxed, response.diagonal, response.tolerance);
        let (inactive, z_o, z_c) = (solved.inactive, solved.z_o, solved.z_c);
        let f = self.downstream.f;
        let (m, nc) = (f.n_mo(), f.frozen + f.counts.core);
        let (mm, dim, count) = (m * m, self.downstream.dim, self.downstream.count);

        // 1. E_corr backwards: h̄, Λ and y, its builders over the arrays.
        self.forward = None;
        let gpu = held.gpu(GPU0);
        let (energies, epsilon) = self.corr_backwards(gpu, h_mo, &mut b, &root, walk, &mut sums)?;

        // 2. A^corr, and z^c from it and ε.
        let multipliers =
            self.inactive_multipliers(call, held, at, &mut sums, &epsilon, inactive)?;

        // 3. Φ backwards, added onto E_corr's: corr + Φ field by field.
        let phi = self.phi_backwards(held.gpu(GPU0), h_mo, b, &root, &mut sums)?;

        // 4. X and A of E_corr + Φ.
        orbital_source(
            manager,
            (dims, basis),
            held,
            &f,
            c,
            (h_mo, part(sums.h_bar, 0, mm), sums.lambda.read()),
            (&mut part_mut(sums.x, 0, mm), &mut self.downstream.a),
            &mut self.downstream.host,
            &mut self.downstream.scratch,
        )?;

        // 5. b_o = g + pack(A) and b_c = Q (y + y^c).
        let gpu = held.gpu(GPU0);
        Pairs::new(m, nc, f.counts.act)?.pack(
            gpu,
            &self.downstream.a,
            &mut self.downstream.packed,
        )?;
        let stream = gpu.stream();
        let end = home(&mut self.downstream.host, "nevpt2 Lagrangian's");
        let (b_o, rest) = self.downstream.work.split_at_mut(count);
        let b_c = &mut rest[..dim];
        let end = turn_read!(stream.download(end, &part(&self.downstream.packed, 0, count))?)?;
        for ((b, g), a) in b_o.iter_mut().zip(gradient).zip(&end[..count]) {
            *b = g + a;
        }
        let end = turn_read!(stream.download(end, &part(&self.downstream.y, 0, dim))?)?;
        b_c.copy_from_slice(&end[..dim]);
        let end = turn_read!(stream.download(end, &vector)?)?;
        let along: f64 = end[..dim].iter().zip(&*b_c).map(|(c, y)| c * y).sum();
        for (b, c) in b_c.iter_mut().zip(&end[..dim]) {
            *b -= along * c;
        }
        self.downstream.host = Some(end);

        // 6. The Z-vector, one column, its unreduced residual held.
        let before = relaxed.counts();
        let (mut products, mut residuals) = ([0], [0.0]);
        self.downstream.block.solve(
            held,
            relaxed,
            (b_o, b_c, &[]),
            diagonal,
            tolerance,
            None,
            None,
            &mut Lambda {
                orbital: z_o,
                ci: z_c,
                theta: &mut [],
                products: &mut products,
                residuals: &mut residuals,
            },
        )?;
        log_zvector("nevpt2 Lagrangian", products[0], before, relaxed.counts());
        let residual = residuals[0];
        if residual.is_nan() || residual > tolerance {
            return Err(Error::numerical(format!(
                "nevpt2 Lagrangian: the Z-vector's unreduced residual is {residual:.3e} after {} \
                 products, above the response tolerance {tolerance:e}",
                products[0]
            )));
        }

        // 7. The gate, on the summed A.
        let asymmetry = self.gate_on_sums(call, held, at, &root, z_o, z_c)?;
        Ok(Lagrangian {
            energies,
            epsilon,
            multipliers,
            phi,
            products: products[0],
            residual,
            asymmetry,
        })
    }

    /// Step 1, E_corr backwards over the walk: h̄, Λ and y into the sums and
    /// the tenants' y, the class energies and ε.
    #[track_caller]
    fn corr_backwards<H: DeviceSliceMut<f64>, X>(
        &mut self,
        gpu: &GpuResources,
        h_mo: Part<'_, f64>,
        b: &mut BRead<'_, '_, PinnedScratch<'a, f64>>,
        root: &Root<'_>,
        walk: impl FnOnce(
            &GpuResources,
            &Built<'_>,
            Option<&Streamed<'_, PinnedScratch<'a, f64>>>,
            &mut EnergyBars<'_>,
            WalkOnto<'_, '_, PinnedScratch<'a, f64>>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<ClassEnergies>,
        sums: &mut Adjoints<'_, H, LambdaAt<'_>, X>,
    ) -> Result<(ClassEnergies, Vec<f64>)> {
        let (f, dim) = (self.downstream.f, self.downstream.dim);
        let Root {
            strings,
            vector,
            parity,
        } = root;
        let (strings, parity) = (*strings, *parity);
        let (h_bar, lambda) = (&mut *sums.h_bar, &mut sums.lambda);

        let got = match self.stage.as_mut() {
            None => reverse(
                gpu,
                &f,
                (
                    h_mo,
                    match &*b {
                        BRead::Lent(b_mo) => *b_mo,
                        BRead::Owned(_) => return Err(on_the_host()),
                    },
                ),
                strings,
                (vector, parity),
                |built, bars, onto, host, scratch| {
                    walk(gpu, built, None, bars, onto, host, scratch)
                },
                (&mut self.arrays, &mut self.bars),
                (
                    h_bar,
                    lambda.reborrow(),
                    &mut part_mut(&mut self.downstream.y, 0, dim),
                ),
                &mut self.downstream.host,
                &mut self.downstream.scratch,
            )?,
            Some(stage) => {
                let (BRead::Owned(b), LambdaAt::Rows(at)) = (b.reborrow(), lambda.reborrow())
                else {
                    return Err(on_the_host());
                };
                let slots = stage.slots.len();
                sc_adjoint_streamed(
                    gpu,
                    &f,
                    (h_mo, b),
                    strings,
                    (vector, parity),
                    |built, source, bars, target, host, scratch| {
                        let onto = WalkOnto::Streamed(target);
                        walk(gpu, built, Some(source), bars, onto, host, scratch)
                    },
                    (&mut self.arrays, &mut self.bars),
                    (h_bar, at, &mut part_mut(&mut self.downstream.y, 0, dim)),
                    &mut self.downstream.host,
                    WalkStage {
                        slots: &mut part_mut(&mut stage.slots, 0, slots),
                        ends: stage.ends.each_mut(),
                        beside: stage.beside,
                    },
                    &mut self.downstream.scratch,
                )?
            }
        };
        Ok(got)
    }

    /// Step 2, A^corr of the sums so far into the tenants' A, and z^c from
    /// it and `epsilon`, into `inactive` and up into the tenants' z.
    #[track_caller]
    fn inactive_multipliers<H: DeviceSliceMut<f64>, X: DeviceSliceMut<f64>>(
        &mut self,
        call: Call<'_>,
        held: &mut Held<'_>,
        at: At<'_>,
        sums: &mut Adjoints<'_, H, LambdaAt<'_>, X>,
        epsilon: &[f64],
        inactive: &mut [f64],
    ) -> Result<zc::Multipliers> {
        let f = self.downstream.f;
        let mm = f.n_mo() * f.n_mo();
        let (manager, dims, basis) = (call.manager, call.dims, call.basis);
        let (c, h_mo) = (at.c, at.h_mo);
        let Adjoints { h_bar, lambda, x } = sums;

        orbital_source(
            manager,
            (dims, basis),
            held,
            &f,
            c,
            (h_mo, part(*h_bar, 0, mm), lambda.read()),
            (&mut part_mut(*x, 0, mm), &mut self.downstream.a),
            &mut self.downstream.host,
            &mut self.downstream.scratch,
        )?;
        let stream = held.gpu(GPU0).stream();
        let end = home(&mut self.downstream.host, "nevpt2 Lagrangian's");
        let mut end = turn_read!(stream.download(end, &part(&self.downstream.a, 0, mm))?)?;
        let multipliers = zc::multipliers(&f, &end[..mm], epsilon, inactive)?;
        end[..mm].copy_from_slice(inactive);
        self.downstream.host = Some(turn_read!(stream.upload(&mut self.downstream.z, end)?)?);
        Ok(multipliers)
    }

    /// Step 3, Φ = ⟨z^c, f⟩ backwards at the root's weight 1, added onto
    /// the sums' h̄ and Λ and the tenants' y: Φ.
    #[track_caller]
    fn phi_backwards<H: DeviceSliceMut<f64>, X>(
        &mut self,
        gpu: &GpuResources,
        h_mo: Part<'_, f64>,
        b: BRead<'_, '_, PinnedScratch<'a, f64>>,
        root: &Root<'_>,
        sums: &mut Adjoints<'_, H, LambdaAt<'_>, X>,
    ) -> Result<f64> {
        let (f, dim) = (self.downstream.f, self.downstream.dim);
        let mm = f.n_mo() * f.n_mo();
        let (strings, vector) = (root.strings, root.vector);
        let (h_bar, lambda) = (&mut *sums.h_bar, &mut sums.lambda);

        zc::adjoint_batched(
            gpu,
            &f,
            (h_mo, b),
            (&mut self.downstream.sigma, strings),
            (&[1.0], vector),
            part(&self.downstream.z, 0, mm),
            (
                h_bar,
                lambda.reborrow(),
                &mut part_mut(&mut self.downstream.y, 0, dim),
                &mut self.downstream.w_act,
            ),
            (&mut self.downstream.host, &mut self.downstream.work[..]),
            &mut self.downstream.scratch,
        )
    }

    /// Step 7, the gate on the summed A at the multipliers `z_o` and `z_c`:
    /// its six blocks, refused past the bar, zeros with the gate off.
    #[track_caller]
    fn gate_on_sums(
        &mut self,
        call: Call<'_>,
        held: &mut Held<'_>,
        at: At<'_>,
        root: &Root<'_>,
        z_o: &[f64],
        z_c: &[f64],
    ) -> Result<[f64; 6]> {
        let (f, dim) = (self.downstream.f, self.downstream.dim);
        let mm = f.n_mo() * f.n_mo();
        let (manager, dims, basis) = (call.manager, call.dims, call.basis);
        let (c, h_ao) = (at.c, at.h_ao);
        let (strings, vector) = (root.strings, root.vector);

        let over = Over {
            roots: vector,
            dim,
            weights: &[1.0],
            mix: &[1.0],
            omega: 1.0,
            zeta: &[],
            theta: &[],
        };
        let worst = match (self.downstream.gated, self.downstream.gate.as_mut()) {
            (true, Some(gate)) => gate.residues(
                GatePoint {
                    manager,
                    dims,
                    basis,
                    held,
                    f: &f,
                    c,
                    h_ao,
                    strings,
                    room: &mut self.downstream.scratch,
                },
                &over,
                Source::Device(part(&self.downstream.a, 0, mm)),
                z_o,
                z_c,
            )?,
            _ => [0.0; 6],
        };
        refuse(self.downstream.method, &worst)
    }
}
