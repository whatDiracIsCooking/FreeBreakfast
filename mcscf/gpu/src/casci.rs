//! Runs the CASCI at fixed orbitals on gpu0, over the SCF's `EriManager`
//! (`docs/casscf.md`, "The energy at fixed orbitals").
//!
//! It is the body of `fb-steps`' `[casci]`, beside the loop that `[casscf]`
//! runs ([`crate::solve`]), so the steps hold their wiring alone: the body
//! of `cpp-final:src/pipeline/casci` over density fitting. At the orbitals
//! in `c`, core, active and the rest:
//!
//! 1. E_core, h_eff and (tu|vw) by [`EriManager::active_space`], read on
//!    the host once into the sigma;
//! 2. the lowest roots of the sets' spin by `fb_ci::solver`'s Davidson
//!    over the sigma on gpu0 in fp64, at the CI's floor, a relative
//!    residual of 1e-12, and at most 100 iterations;
//! 3. each root's spin-summed 1-RDM γ ([`Sigma::rdm1`]), and its natural
//!    occupations, γ's eigenvalues by one `syevd` a root on gpu0,
//!    descending, read with γ after the last enqueue.
//!
//! **Over a restricted space** (`docs/rasscf.md`, "The space"), the
//! caller builds the sets and the space by [`determinants`] from the
//! [`ras::Spec`], and hands them to `fb-ci`'s restricted sigma and to the
//! solver as it hands a CAS's: the stages are the same, over the space's
//! dimension in the full layout.
//!
//! **Its scratch is the caller's step scratch**, laid out by
//! [`Spans::new`] in `mem_budget` after what the caller's layouts already
//! hold, and carved once a body ([`Spans::carve`]), the manager call's
//! scratch among them; C, the strings and the sigma are the caller's
//! tenants.

use crate::home;
use crate::ras;
use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::solver::{Roots, Solver, Solving};
use fb_ci::strings::{DeviceStringSet, Space, StringSet};
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};

/// The GPU the CASCI runs on: the privileged one.
const GPU0: usize = 0;

/// The CI's relative residual tolerance: its floor, at which a CASCI's one
/// solve is made (`docs/casscf.md`, "The loop").
const CI_TOLERANCE: f64 = 1e-12;
/// The CI's most Davidson iterations, the C++ tree's.
const CI_ITERATIONS: usize = 100;

/// Returns the CI's determinants over `n_act` active orbitals holding
/// `nelec = (N_α, N_β)` electrons, of a CAS or of the restricted space
/// `ras`.
///
/// They are a CAS's two sets ([`StringSet::new`]) and no space for `ras`
/// `None`; over the restricted space `ras` (`docs/rasscf.md`, "The space"),
/// each spin's set at one more hole and one more electron than its limits,
/// and the space and its extended space over the two, for `fb-ci`'s
/// [`SigmaSpans::restricted`] and the device tables'
/// [`DeviceStringSet::upload_space`].
///
/// ```
/// use fb_mcscf::casci::determinants;
/// use fb_mcscf::ras::Spec;
///
/// // A CAS(6, 6) singlet: 20 strings a spin and one block.
/// let ((alpha, _), space) = determinants(6, (3, 3), None).unwrap();
/// assert_eq!((alpha.count(), space.is_none()), (20, true));
///
/// // ras = [2, 2, 2] at two holes and two electrons.
/// let spec = Spec::new([2, 2, 2], (3, 3), (0, Some(2)), Some(2)).unwrap();
/// let (_, space) = determinants(6, (3, 3), Some(&spec)).unwrap();
/// let (space, extended) = space.unwrap();
/// assert!(space.dimension() < extended.dimension() && extended.dimension() <= 400);
/// ```
///
/// # Errors
/// [`StringSet::restricted`]'s and [`Space::new`]'s refusals.
#[debug_requires(
    ras.is_none_or(|r| r.ras().iter().sum::<usize>() == n_act && r.nelec() == nelec),
    "the spec is over these orbitals and electrons"
)]
#[expect(
    clippy::type_complexity,
    reason = "the two sets and the two spaces, as fb-ci's sigma and uploads take them"
)]
pub fn determinants(
    n_act: usize,
    nelec: (usize, usize),
    ras: Option<&ras::Spec>,
) -> Result<((StringSet, StringSet), Option<(Space, Space)>)> {
    let Some(spec) = ras else {
        return Ok((
            (
                StringSet::new(n_act, nelec.0)?,
                StringSet::new(n_act, nelec.1)?,
            ),
            None,
        ));
    };
    let ([n1, _, n3], h, e) = (spec.ras(), spec.max_holes(), spec.max_electrons());
    let set = |n_e| StringSet::restricted(n_act, n_e, n1, n3, h + 1, e + 1);
    let (alpha, beta) = (set(nelec.0)?, set(nelec.1)?);
    let both = spaces(&alpha, &beta, spec)?;
    Ok(((alpha, beta), Some(both)))
}

/// `spec`'s space over [`determinants`]' sets and its extended space: one
/// hole fewer than the fewest, one more hole and one more electron than
/// the most (`docs/rasscf.md`, "The space").
pub(crate) fn spaces(
    alpha: &StringSet,
    beta: &StringSet,
    spec: &ras::Spec,
) -> Result<(Space, Space)> {
    let (least, h, e) = (spec.min_holes(), spec.max_holes(), spec.max_electrons());
    Ok((
        Space::new(alpha, beta, least, h, e)?,
        Space::new(alpha, beta, least.saturating_sub(1), h + 1, e + 1)?,
    ))
}

/// What a CASCI is over.
#[derive(Clone, Copy)]
struct Shape {
    n_ao: usize,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    roots: usize,
    /// A CI vector's length in the full layout.
    dim: usize,
}

/// The CASCI's tenants of the caller's scratch: the one layout
/// `mem_budget` declares and the body carves.
pub struct Spans {
    shape: Shape,
    solver: Solver,
    integrals: Span<f64>,
    ppaa: Span<f64>,
    papa: Span<f64>,
    vectors: Span<f64>,
    results: Span<f64>,
    eigen: Span<f64>,
    work: Span<f64>,
    info: Span<i32>,
    rdm: Span<f64>,
    active_space: ActiveSpaceScratch<Span<f64>>,
    slab: Span<f64>,
    h_integrals: Span<f64>,
    staging: Span<f64>,
    h_results: Span<f64>,
    h_info: Span<i32>,
}

impl Spans {
    /// The CASCI's tenants after what `device` and `pinned` already hold,
    /// for the `n_roots` lowest roots over `alpha` and `beta` through
    /// `sigma`, at `n_mo` orbitals of which `n_core` core and `n_act`
    /// active, over the manager of `dims`; `lwork` is `syevd`'s work at an
    /// order. On gpu0: the active-space integrals (`n_act² + n_act⁴ + 2
    /// n_mo² n_act²`), the roots' vectors, each root's γ and occupations,
    /// γ's copy for its eigensolve, its work and flags, the 1-RDM's sigma
    /// scratch, [`Solver::new`]'s and the manager call's
    /// ([`EriManager::active_space_scratch`]). Pinned: the manager call's slab
    /// (`n_aux n_act n_mo`), the integrals' host end, the sigma's staging
    /// and the results' and flags' host ends.
    ///
    /// # Errors
    /// [`Solver::new`]'s refusal of the roots, and `lwork`'s.
    #[debug_requires(
        eq!(alpha.n_orbitals(), n_act) && eq!(beta.n_orbitals(), n_act),
        "the strings span the active orbitals"
    )]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        dims: &EriDims,
        (sigma, alpha, beta): (&SigmaSpans, &StringSet, &StringSet),
        (n_mo, n_core, n_act): (usize, usize, usize),
        n_roots: usize,
        mut lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Spans> {
        let (m, a, r) = (n_mo, n_act, n_roots);
        let dim = sigma.dim(CiLayout::Full);
        let ints = a * a + a.pow(4);
        let shape = Shape {
            n_ao: dims.n_ao,
            n_mo: m,
            n_core,
            n_act: a,
            roots: r,
            dim,
        };
        Ok(Spans {
            shape,
            integrals: device.span(ints),
            ppaa: device.span(m * m * a * a),
            papa: device.span(m * m * a * a),
            vectors: device.span(r * dim),
            results: device.span(r * a * a + r * a),
            eigen: device.span(r * a * a),
            work: device.span(lwork(a)?),
            info: device.span(r),
            rdm: device.span(sigma.scratch_len(CiLayout::Full)),
            solver: Solver::new(device, pinned, sigma, (alpha, beta), r, lwork)?,
            active_space: EriManager::active_space_scratch(device, dims, (m, a)),
            slab: pinned.span(dims.n_aux * a * m),
            h_integrals: pinned.span(ints),
            staging: pinned.span(sigma.staging_len()),
            h_results: pinned.span(r * a * a + r * a),
            h_info: pinned.span(r),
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
        let pin = |span| scratch.pinned(GPU0, span);
        Tenants {
            shape: self.shape,
            solving: self.solver.carve(scratch),
            integrals: dev(self.integrals),
            ppaa: dev(self.ppaa),
            papa: dev(self.papa),
            vectors: dev(self.vectors),
            results: dev(self.results),
            eigen: dev(self.eigen),
            work: dev(self.work),
            info: scratch.device(GPU0, self.info),
            rdm: dev(self.rdm),
            active_space: self.active_space.carve(scratch),
            slab: pin(self.slab),
            h_integrals: Some(pin(self.h_integrals)),
            staging: Some(pin(self.staging)),
            h_results: Some(pin(self.h_results)),
            h_info: Some(scratch.pinned(GPU0, self.h_info)),
        }
    }
}

/// The CASCI's tenants for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    solving: Solving<'a>,
    integrals: DeviceScratch<'a, f64>,
    ppaa: DeviceScratch<'a, f64>,
    papa: DeviceScratch<'a, f64>,
    vectors: DeviceScratch<'a, f64>,
    /// Each root's γ, then its eigenvalues.
    results: DeviceScratch<'a, f64>,
    eigen: DeviceScratch<'a, f64>,
    work: DeviceScratch<'a, f64>,
    info: DeviceScratch<'a, i32>,
    rdm: DeviceScratch<'a, f64>,
    active_space: ActiveSpaceScratch<DeviceScratch<'a, f64>>,
    slab: PinnedScratch<'a, f64>,
    /// The host ends, home between reads; `None` once a read has failed.
    h_integrals: Option<PinnedScratch<'a, f64>>,
    staging: Option<PinnedScratch<'a, f64>>,
    h_results: Option<PinnedScratch<'a, f64>>,
    h_info: Option<PinnedScratch<'a, i32>>,
}

impl Tenants<'_> {
    /// The roots' CI vectors [`Self::solve`] left on gpu0, root k at
    /// `[k dim, (k + 1) dim)` in the full layout, `dim` the sigma's: for a
    /// caller that keeps them past the body, a perturbation theory over the
    /// CASCI's roots among them. Before a solve their contents are
    /// undefined.
    #[must_use]
    pub fn vectors(&self) -> Part<'_, f64> {
        part(&self.vectors, 0, self.shape.roots * self.shape.dim)
    }

    /// The CASCI of the roots the tenants were laid out for at the
    /// orbitals `c` (`n_ao × n_mo`: the core, the active space, the rest),
    /// over the manager `manager` of `dims` and `basis` (the SCF's, with
    /// the GPU guards and the manager's in `held`, made at a least holding
    /// [`EriManager::active_space_least`]'s), by the module's three
    /// stages. `h` is the core Hamiltonian on gpu0, `e_nuc` the nuclear
    /// repulsion; `sigma` takes the
    /// integrals, over `alpha` and `beta`, the device copies of the sets
    /// the tenants were laid out for. Each root's γ, `n_act × n_act`,
    /// lands in `rdm1` at `k n_act²` and its natural occupations,
    /// descending, in `occupations` at `k n_act`.
    ///
    /// Returns E_core, nuclear repulsion included, and the roots.
    ///
    /// # Errors
    /// The manager call's, the solver's (`MaxIterationsExceeded`, a root
    /// of the wrong spin), a copy's or a launch's failure; `Numerical` for
    /// a `syevd` flag.
    ///
    /// # Panics
    /// If an earlier call's read failed, which took a host end with it.
    #[debug_requires(
        eq!(h.len(), self.shape.n_ao * self.shape.n_ao)
            && eq!(c.len(), self.shape.n_ao * self.shape.n_mo),
        "h is n_ao × n_ao and C n_ao × n_mo"
    )]
    #[debug_requires(
        eq!(rdm1.len(), self.shape.roots * self.shape.n_act * self.shape.n_act)
            && eq!(occupations.len(), self.shape.roots * self.shape.n_act),
        "a γ and an occupation vector a root"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager, the orbitals, the CI's sigma and sets, and the outputs"
    )]
    pub fn solve(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (h, c, e_nuc): (Part<'_, f64>, Part<'_, f64>, f64),
        sigma: &mut Sigma,
        (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
        (rdm1, occupations): (&mut [f64], &mut [f64]),
    ) -> Result<(f64, Roots)> {
        let s = self.shape;
        let (m, a, r, dim) = (s.n_mo, s.n_act, s.roots, s.dim);
        let core_energy = {
            let (h_eff, eri) = split_at_mut(&mut self.integrals, a * a);
            let mut into = ActiveSpaceInto {
                h_eff,
                eri,
                ppaa: part_mut(&mut self.ppaa, 0, m * m * a * a),
                papa: part_mut(&mut self.papa, 0, m * m * a * a),
            };
            manager.active_space(
                dims,
                basis,
                held,
                (h, c, m),
                (s.n_core, a),
                e_nuc,
                (&mut self.active_space, &mut self.slab),
                &mut into,
            )?
        };
        // The CI's first turn reads its integrals: (tu|vw) column-major is
        // its row-major (wv|ut), the same element by the 8-fold symmetry.
        let stream = held.gpu(GPU0).stream();
        let ints = part(&self.integrals, 0, a * a + a.pow(4));
        let host = home(&mut self.h_integrals, "integrals");
        let host = turn_read!(stream.download(host, &ints)?)?;
        let (h_eff, eri) = host.split_at(a * a);
        let staging = home(&mut self.staging, "staging");
        let staging = sigma.set_integrals(stream, core_energy, h_eff, eri, staging)?;
        self.staging = Some(turn_read!(staging)?);
        self.h_integrals = Some(host);

        // The roots.
        let limits = (CI_TOLERANCE, CI_ITERATIONS);
        let vectors = &mut self.vectors;
        let roots = (self.solving).solve(held, sigma, (alpha, beta), limits, None, vectors)?;

        // Each root's γ, and its eigenvalues from a copy.
        let gpu = &*held.gpu(GPU0);
        for k in 0..r {
            let ck = part(&self.vectors, k * dim, dim);
            let mut gamma = part_mut(&mut self.results, k * a * a, a * a);
            sigma.rdm1(
                gpu,
                alpha,
                beta,
                CiLayout::Full,
                &ck,
                &mut gamma,
                &mut self.rdm,
            )?;
        }
        gpu.stream()
            .copy_device(&mut self.eigen, &part(&self.results, 0, r * a * a))?;
        for k in 0..r {
            gpu.syevd(
                a,
                &mut part_mut(&mut self.eigen, k * a * a, a * a),
                &mut part_mut(&mut self.results, r * a * a + k * a, a),
                &mut self.work,
                &mut part_mut(&mut self.info, k, 1),
            )?;
        }
        let read = (gpu.stream())
            .download(
                home(&mut self.h_results, "results"),
                &part(&self.results, 0, r * a * (a + 1)),
            )?
            .join(
                gpu.stream()
                    .download(home(&mut self.h_info, "flags"), &part(&self.info, 0, r))?,
            )?;
        let (host, flags) = turn_read!(read)?;
        if let Some((k, flag)) = flags.iter().take(r).enumerate().find(|(_, f)| **f != 0) {
            return Err(Error::numerical(format!(
                "casci: root {k}'s 1-RDM eigensolve returned flag {flag}"
            )));
        }
        rdm1.copy_from_slice(&host[..r * a * a]);
        for k in 0..r {
            let w = &host[r * a * a + k * a..][..a];
            for (o, x) in occupations[k * a..][..a].iter_mut().zip(w.iter().rev()) {
                *o = *x;
            }
        }
        self.h_results = Some(host);
        self.h_info = Some(flags);
        Ok((core_energy, roots))
    }
}
