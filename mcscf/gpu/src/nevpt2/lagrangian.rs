//! The single-state NEVPT2 Lagrangian of a one-root DF-CASSCF and its
//! Z-vector (`docs/nevpt2_gradient.md`, "The single-state Lagrangian",
//! "The Z-vector's right-hand sides"): the port of the Lagrangian half of
//! `cpp-final:src/nevpt2/gradient/lagrangian.cpp`'s `lagrangian_gradient`,
//! as `sc_gradient` and `pc_gradient` call it, up to the gate (its README's
//! "The nuclear gradient", "The Z-vector's floor", "PC-NEVPT2").
//!
//! ```text
//! L = E_cas + E_corr + Z · g_orb + z · g_ci + ⟨z^c, f⟩        g_ci = 2 (H₀ − E) c
//! ```
//!
//! [`Tenants::lagrangian`] runs, on gpu0, one code path for SC and PC, the
//! class walk the caller's (SC's
//! [`class_energies_adjoint`](super::sc_adjoint::class_energies_adjoint), or
//! PC's through [`super::pc_adjoint`]):
//!
//! 1. **E_corr backwards**, [`sc_adjoint`] over the walk: h̄, Λ and y, raw,
//!    and ε.
//! 2. **A^corr**, [`orbital_source`] over E_corr's h̄ and Λ, and **z^c**,
//!    [`zc::multipliers`] of A^corr and ε.
//! 3. **Φ = ⟨z^c, f⟩ backwards**, [`zc::adjoint`] at the root's weight 1,
//!    added onto E_corr's h̄, Λ and y: corr + Φ field by field.
//! 4. **X and A of E_corr + Φ**, [`orbital_source`] over the sums.
//! 5. **The right-hand sides** in the energy's rows: over the packed pairs
//!    `b_o = g + pack(A)`, g the CASSCF's own orbital gradient (below its
//!    convergence, kept), and the root's CI rows `b_c = Q (y + y^c)`,
//!    `Q = 1 − c cᵀ`; no rotation rows at one root.
//! 6. **The Z-vector**, [`BlockTenants::solve`] at one column on the
//!    caller's H̃ ([`RelaxedHessian`]), to `[casscf] response_tolerance`;
//!    its unreduced residual held to that tolerance. (Z, z) come back in
//!    the solve's coordinates, z unweighted in PySCF's `gen_g_hop`'s,
//!    which is what `fb_mcscf::gradient`'s Lagrangian takes.
//!
//! The caller's h̄, Λ and X are left the sums' (the extra MO adjoint of the
//! derivative pass, `docs/nevpt2_gradient.md`, "The derivative pass"); A and
//! y + y^c stay in the tenants ([`Tenants::a`], [`Tenants::y`]).
//!
//! **Its scratch is the caller's step scratch**: laid out by [`Spans::new`]
//! in `mem_budget` and carved once a body ([`Spans::carve`]). It holds the
//! builders' arrays and their bars, y, A, z^c, 𝒲, the packed A, one
//! scratch the walk, the orbital source and Φ's adjoint reuse in turn, Φ's
//! own sigma tables (H̃ holds the caller's two), the block solve's tenants
//! at one column, and a host end. H̃ and its tenants are the caller's, built
//! at the root's RDMs as `casscf_response` builds them.
//!
//! | C++ (`free_breakfast::nevpt2`) | Here |
//! |---|---|
//! | `lagrangian_gradient` up to the gate, `sc_gradient`, `pc_gradient` | [`Tenants::lagrangian`], the walk passed in |
//! | `add_adjoint` | [`zc::adjoint`] adding onto E_corr's h̄, Λ and y, then one [`orbital_source`] over the sums |
//! | `lagrangian_zvector` at one column | [`BlockTenants::solve`] on the caller's H̃ |
//! | `active_strings`, `casscf_integrals`, `response::fock`, the H̃ inside the call | the caller's strings and H̃ |
//! | `ScGradient`'s energies, `zc` and multipliers | [`Lagrangian`], and the caller's z^c, Z and z |
//! | `lagrangian_asymmetry`, `check_asymmetry` | not here: the gate (#3507) |

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};

use super::adjoint::{Built, Functional, orbital_source, sc_adjoint};
use super::sc::ClassEnergies;
use super::sc_adjoint::EnergyBars;
use super::zc;
use crate::home;
use crate::orbital_pairs::Pairs;
use crate::relaxed_hessian::RelaxedHessian;
use crate::zvector::{BlockSpans, BlockTenants, Lambda};

/// The GPU the Lagrangian runs on: the privileged one.
const GPU0: usize = 0;

/// What [`Tenants::lagrangian`] returns beside the sums it leaves.
#[derive(Clone, Debug)]
pub struct Lagrangian {
    /// The walk's class energies.
    pub energies: ClassEnergies,
    /// ε over every orbital, the builders'.
    pub epsilon: Vec<f64>,
    /// max |z^c| and the smallest inactive gap.
    pub multipliers: zc::Multipliers,
    /// Φ = ⟨z^c, f⟩ at the point.
    pub phi: f64,
    /// The products of H̃ the solve took.
    pub products: usize,
    /// Its unreduced residual, at or under the tolerance.
    pub residual: f64,
}

/// The Lagrangian's tenants of the caller's scratch: the one layout
/// `mem_budget` declares and the body carves ([`Spans::carve`]).
pub struct Spans {
    f: Functional,
    dim: usize,
    count: usize,
    arrays: Span<f64>,
    bars: Span<f64>,
    y: Span<f64>,
    a: Span<f64>,
    z: Span<f64>,
    w_act: Span<f64>,
    packed: Span<f64>,
    scratch: Span<f64>,
    sigma: SigmaSpans,
    block: BlockSpans,
    host: Span<f64>,
    work: Span<f64>,
}

/// The Lagrangian's tenants carved from a lease for one body
/// ([`Spans::carve`]).
pub struct Tenants<'a> {
    f: Functional,
    dim: usize,
    count: usize,
    arrays: DeviceScratch<'a, f64>,
    bars: DeviceScratch<'a, f64>,
    y: DeviceScratch<'a, f64>,
    a: DeviceScratch<'a, f64>,
    z: DeviceScratch<'a, f64>,
    w_act: DeviceScratch<'a, f64>,
    packed: DeviceScratch<'a, f64>,
    scratch: DeviceScratch<'a, f64>,
    sigma: Sigma<'a>,
    block: BlockTenants<'a>,
    host: Option<PinnedScratch<'a, f64>>,
    work: PinnedScratch<'a, f64>,
}

impl Spans {
    /// The tenants after what `device` and `pinned` already hold, for the
    /// functional `f` of one root over the strings `alpha` and `beta`,
    /// `n_ao` AO functions, and a class walk taking `walk`'s `(device,
    /// pinned)` doubles. On gpu0: the builders' arrays and their bars
    /// ([`Functional::arrays_len`] each), y (the CI dimension), A, z^c
    /// (`n_mo²` each), 𝒲 (`n_act²`), the packed pairs, one scratch the most
    /// of [`Functional::adjoint_scratch`]'s beside the walk's,
    /// [`Functional::source_scratch`]'s and [`zc::adjoint_scratch`]'s, Φ's
    /// sigma tables, and [`BlockSpans::new`]'s at one root and one column.
    /// Pinned: a host end the most of theirs and of A's and y's reads, and
    /// a host work the more of Φ's and the right-hand sides'.
    ///
    /// # Errors
    /// `InvalidConfig` for an einsum or its adjoint the lowering refuses,
    /// or orbitals the pairs refuse; the sigma's layout's.
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        (alpha, beta): (&StringSet, &StringSet),
        n_ao: usize,
        walk: (usize, usize),
    ) -> Result<Spans> {
        let (m, act) = (f.n_mo(), f.counts.act);
        let dim = alpha.count() * beta.count();
        let count = Pairs::new(m, f.frozen + f.counts.core, act)?.count();
        let sigma = SigmaSpans::new(device, alpha, beta)?;
        let (ad, ap) = f.adjoint_scratch(dim)?;
        let (sd, sp) = f.source_scratch(n_ao);
        let (zd, zp, zw) = zc::adjoint_scratch(f, 1, &sigma);
        // Φ's host work, then the right-hand sides b_o and b_c.
        let work = zw.max(count + dim);
        let scratch = ad.max(walk.0).max(sd).max(zd);
        let host = [ap, walk.1, sp, zp, m * m, dim, count]
            .into_iter()
            .max()
            .unwrap_or(1);
        let len = f.arrays_len();
        Ok(Spans {
            f: *f,
            dim,
            count,
            arrays: device.span(len),
            bars: device.span(len),
            y: device.span(dim),
            a: device.span(m * m),
            z: device.span(m * m),
            w_act: device.span(act * act),
            packed: device.span(count),
            scratch: device.span(scratch),
            sigma,
            block: BlockSpans::new(device, pinned, (count, 1, dim), 1),
            host: pinned.span(host),
            work: pinned.span(work),
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        Tenants {
            f: self.f,
            dim: self.dim,
            count: self.count,
            arrays: dev(self.arrays),
            bars: dev(self.bars),
            y: dev(self.y),
            a: dev(self.a),
            z: dev(self.z),
            w_act: dev(self.w_act),
            packed: dev(self.packed),
            scratch: dev(self.scratch),
            sigma: self.sigma.carve(scratch, GPU0),
            block: self.block.carve(scratch),
            host: Some(scratch.pinned(GPU0, self.host)),
            work: scratch.pinned(GPU0, self.work),
        }
    }
}

impl<'a> Tenants<'a> {
    /// A of E_corr + Φ, `n_mo²` column-major on gpu0, A_pq at
    /// `p + n_mo q`, after [`Self::lagrangian`].
    #[must_use]
    pub fn a(&self) -> Part<'_, f64> {
        part(&self.a, 0, self.a.len())
    }

    /// y + y^c, raw, the root's CI vector's layout on gpu0, after
    /// [`Self::lagrangian`].
    #[must_use]
    pub fn y(&self) -> Part<'_, f64> {
        part(&self.y, 0, self.y.len())
    }

    /// The single-state Lagrangian (the module's steps) at the orbitals `c`
    /// (`n_ao × n_mo` column-major), `h_mo` = Cᵀ h C (`n_mo²`) and `b_mo`,
    /// B over every orbital in `[p][q][Q]`, all on gpu0, and the root
    /// `vector`, unit, in the full layout over `strings`, with the class
    /// walk `walk` ([`sc_adjoint`]'s, handed gpu0 first). `relaxed` is H̃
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
    /// `EriManager::lambda_least(dims, (n_mo, n_mo))`.
    ///
    /// # Errors
    /// [`sc_adjoint`]'s, the walk's, [`orbital_source`]'s,
    /// [`zc::multipliers`]' (`Numerical` for a near-degenerate inactive
    /// pair A resolves), [`zc::adjoint`]'s and [`BlockTenants::solve`]'s;
    /// `Numerical` for a Z-vector whose unreduced residual is past
    /// `tolerance`; a read's, a pack's or an enqueue's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took the host
    /// end with it; [`sc_adjoint`]'s, [`orbital_source`]'s and
    /// [`BlockTenants::solve`]'s.
    #[debug_requires(
        eq!(c.len(), dims.n_ao * self.f.n_mo())
            && eq!(h_mo.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(b_mo.len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo()),
        "C is n_ao × n_mo, h n_mo² and B n_aux n_mo²"
    )]
    #[debug_requires(eq!(vector.len(), self.dim), "the root is the CI dimension long")]
    #[debug_requires(
        eq!(relaxed.weights.len(), 1) && relaxed.weights[0] == 1.0,
        "H̃ is one root's, at weight 1"
    )]
    #[debug_requires(
        eq!(gradient.len(), self.count) && eq!(diagonal.len(), self.count),
        "g and diag(H) are over the packed pairs"
    )]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(h_bar.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(lambda.len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo())
            && eq!(x.len(), self.f.n_mo() * self.f.n_mo()),
        "h̄ and X are n_mo², Λ n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(inactive.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(z_o.len(), self.count)
            && eq!(z_c.len(), self.dim),
        "z^c is n_mo², Z over the pairs and z the CI dimension"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, the walk, the solve and the sums"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    #[allow(clippy::too_many_lines, reason = "the module's steps, in order")]
    #[track_caller]
    pub fn lagrangian(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (strings, vector): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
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
        let f = self.f;
        let (m, nc) = (f.n_mo(), f.frozen + f.counts.core);
        let (mm, dim, count) = (m * m, self.dim, self.count);

        // 1. E_corr backwards: h̄, Λ and y.
        let (energies, epsilon) = {
            let gpu: &GpuResources = held.gpu(GPU0);
            sc_adjoint(
                gpu,
                &f,
                (h_mo, b_mo),
                strings,
                &vector,
                |built, bars, lambda, host, scratch| walk(gpu, built, bars, lambda, host, scratch),
                (&mut self.arrays, &mut self.bars),
                (h_bar, lambda, &mut self.y),
                &mut self.host,
                &mut self.scratch,
            )?
        };

        // 2. A^corr, and z^c from it and ε.
        orbital_source(
            manager,
            (dims, basis),
            held,
            &f,
            c,
            (h_mo, part(h_bar, 0, mm), part(lambda, 0, lambda.len())),
            (&mut part_mut(x, 0, mm), &mut self.a),
            &mut self.host,
            &mut self.scratch,
        )?;
        let stream = held.gpu(GPU0).stream();
        let end = home(&mut self.host, "nevpt2 Lagrangian's");
        let mut end = turn_read!(stream.download(end, &part(&self.a, 0, mm))?)?;
        let multipliers = zc::multipliers(&f, &end[..mm], &epsilon, inactive)?;
        end[..mm].copy_from_slice(inactive);
        self.host = Some(turn_read!(stream.upload(&mut self.z, end)?)?);

        // 3. Φ backwards, added onto E_corr's: corr + Φ field by field.
        let phi = zc::adjoint(
            held.gpu(GPU0),
            &f,
            (h_mo, b_mo),
            (&mut self.sigma, strings),
            (&[1.0], vector),
            part(&self.z, 0, mm),
            (h_bar, lambda, &mut self.y, &mut self.w_act),
            (&mut self.host, &mut self.work[..]),
            &mut self.scratch,
        )?;

        // 4. X and A of E_corr + Φ.
        orbital_source(
            manager,
            (dims, basis),
            held,
            &f,
            c,
            (h_mo, part(h_bar, 0, mm), part(lambda, 0, lambda.len())),
            (&mut part_mut(x, 0, mm), &mut self.a),
            &mut self.host,
            &mut self.scratch,
        )?;

        // 5. b_o = g + pack(A) and b_c = Q (y + y^c).
        let gpu = held.gpu(GPU0);
        Pairs::new(m, nc, f.counts.act)?.pack(gpu, &self.a, &mut self.packed)?;
        let stream = gpu.stream();
        let end = home(&mut self.host, "nevpt2 Lagrangian's");
        let (b_o, rest) = self.work.split_at_mut(count);
        let b_c = &mut rest[..dim];
        let end = turn_read!(stream.download(end, &part(&self.packed, 0, count))?)?;
        for ((b, g), a) in b_o.iter_mut().zip(gradient).zip(&end[..count]) {
            *b = g + a;
        }
        let end = turn_read!(stream.download(end, &part(&self.y, 0, dim))?)?;
        b_c.copy_from_slice(&end[..dim]);
        let end = turn_read!(stream.download(end, &vector)?)?;
        let along: f64 = end[..dim].iter().zip(&*b_c).map(|(c, y)| c * y).sum();
        for (b, c) in b_c.iter_mut().zip(&end[..dim]) {
            *b -= along * c;
        }
        self.host = Some(end);

        // 6. The Z-vector, one column, its unreduced residual held.
        let (mut products, mut residuals) = ([0], [0.0]);
        self.block.solve(
            held,
            relaxed,
            (b_o, b_c, &[]),
            diagonal,
            tolerance,
            None,
            &mut Lambda {
                orbital: z_o,
                ci: z_c,
                theta: &mut [],
                products: &mut products,
                residuals: &mut residuals,
            },
        )?;
        let residual = residuals[0];
        if residual.is_nan() || residual > tolerance {
            return Err(Error::numerical(format!(
                "nevpt2 Lagrangian: the Z-vector's unreduced residual is {residual:.3e} after {} \
                 products, above the response tolerance {tolerance:e}",
                products[0]
            )));
        }
        Ok(Lagrangian {
            energies,
            epsilon,
            multipliers,
            phi,
            products: products[0],
            residual,
        })
    }
}
