//! `casscf_response`'s `compute` in its stages: the point every stage is
//! at, the active-space integrals into the sigma, the right-hand sides
//! and the solve's call.

use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriManager};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::nac;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;

use super::super::coupling::{gap, pair};
use super::super::dynamic::{Into, Kept, Solves, System};
use super::super::files::root;
use super::CasscfResponseOutput;
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::casscf::CasscfStep;
use crate::steps::selection::Space;
use crate::{CasscfOutput, CoreHamiltonianOutput};

/// The point `casscf_response` solves at: the CASSCF's C, roots,
/// energies and weights, h, the manager, the space's extents (`m`
/// orbitals, `nc` core, `a` active, `count` pairs, `dim` determinants a
/// root, `roots` roots), the functional's root or a coupling's pair, the
/// solves' count and tolerance, and whether the weights are dynamic.
pub(super) struct Point<'a> {
    pub(super) shared: &'a Shared,
    pub(super) manager: &'a EriManager,
    pub(super) h: Part<'a, f64>,
    pub(super) c: Part<'a, f64>,
    pub(super) vectors: Part<'a, f64>,
    pub(super) energies: &'a [f64],
    pub(super) weights: &'a [f64],
    pub(super) m: usize,
    pub(super) nc: usize,
    pub(super) a: usize,
    pub(super) count: usize,
    pub(super) dim: usize,
    pub(super) roots: usize,
    pub(super) pair: Option<(usize, usize)>,
    pub(super) root: usize,
    pub(super) solves: usize,
    pub(super) dynamic: bool,
    pub(super) tolerance: f64,
}

impl<'a> Point<'a> {
    /// The point of `out`'s solves over `space` and `out`'s strings,
    /// at `casscf`'s solution and `core`'s h: the right-hand sides are
    /// the functional's, or every root's g_r and a coupling's g^(IJ) past
    /// them, v with dynamic weights alone; the tolerance `[casscf]
    /// response_tolerance`, a coupling's by [`nac::tolerance`].
    ///
    /// # Errors
    /// [`Pairs::new`]'s; `Unsupported` for a coupling's gap under 1e-10
    /// without `[nac] mult_ediff`.
    pub(super) fn new(
        shared: &'a Shared,
        space: &Space,
        out: &CasscfResponseOutput,
        casscf: &'a CasscfOutput,
        core: &'a CoreHamiltonianOutput,
        manager: &'a EriManager,
    ) -> Result<Self> {
        let (roots, pair) = (out.one_hot.len(), pair(&shared.config));
        let (solves, dynamic) = (out.residuals.len(), !out.mix.is_empty());
        let (n, a, nc) = (shared.dims.n_ao, space.n_act, space.n_core);
        let m = n;
        let (dim, count) = (
            out.sets.0.count() * out.sets.1.count(),
            Pairs::new(m, nc, a)?.count(),
        );
        let tolerance = shared.options::<CasscfStep>().response_tolerance;
        let tolerance = match pair {
            Some(pair) => nac::tolerance(tolerance, gap(&shared.config, casscf.energies(), pair)?),
            None => tolerance,
        };
        Ok(Self {
            shared,
            manager,
            h: part(core.h(), 0, n * n),
            c: part(casscf.c(), 0, n * m),
            vectors: part(casscf.vectors(), 0, dim * roots),
            energies: casscf.energies(),
            weights: casscf.weights(),
            m,
            nc,
            a,
            count,
            dim,
            roots,
            pair,
            root: root(&shared.config),
            solves,
            dynamic,
            tolerance,
        })
    }

    /// The system the solves read: the right-hand sides `gradients`, H's
    /// diagonal `diagonal` over the pairs, and the CI the coupled solve
    /// reads, H₀'s `sigma` over its strings `alpha` and `beta`, at
    /// `vectors`, the point's roots.
    pub(super) fn system<'s>(
        &'s self,
        gradients: &'s Part<'s, f64>,
        diagonal: &'s [f64],
        sigma: &'s Sigma<'s>,
        alpha: &'s DeviceStringSet<'s>,
        beta: &'s DeviceStringSet<'s>,
    ) -> System<'s> {
        System {
            gradients,
            diagonal,
            tolerance: self.tolerance,
            energies: self.energies,
            root: self.root,
            sigma,
            alpha,
            beta,
            vectors: &self.vectors,
        }
    }
}

/// The active-space integrals' tenants on gpu0: h_eff, (tu|vw), ppaa and
/// papa.
pub(crate) struct Integrals<'l> {
    h_eff: DeviceScratch<'l, f64>,
    eri: DeviceScratch<'l, f64>,
    ppaa: DeviceScratch<'l, f64>,
    papa: DeviceScratch<'l, f64>,
}

impl<'l> Integrals<'l> {
    /// The tenants from `scratch`, at the layout's spans of h_eff,
    /// (tu|vw), ppaa and papa, in that order.
    pub(crate) fn carve([h_eff, eri, ppaa, papa]: [Span<f64>; 4], scratch: &'l Lease<'_>) -> Self {
        let dev = |span| scratch.device(GPU0, span);
        Self {
            h_eff: dev(h_eff),
            eri: dev(eri),
            ppaa: dev(ppaa),
            papa: dev(papa),
        }
    }

    /// The tenants as [`EriManager::active_space`] fills them, for `m`
    /// orbitals of `a` active.
    pub(crate) fn parts(&mut self, m: usize, a: usize) -> ActiveSpaceInto<'_> {
        ActiveSpaceInto {
            h_eff: part_mut(&mut self.h_eff, 0, a * a),
            eri: part_mut(&mut self.eri, 0, a.pow(4)),
            ppaa: part_mut(&mut self.ppaa, 0, m * m * a * a),
            papa: part_mut(&mut self.papa, 0, m * m * a * a),
        }
    }
}

/// The Fock build's tenants on gpu0: F^I, F^A, the generalized F and the
/// packed gradient.
pub(crate) struct Focks<'l> {
    inactive: DeviceScratch<'l, f64>,
    active: DeviceScratch<'l, f64>,
    generalized: DeviceScratch<'l, f64>,
    gradient: DeviceScratch<'l, f64>,
}

impl<'l> Focks<'l> {
    /// The tenants from `scratch`, at the layout's `matrices`.
    pub(crate) fn carve(spans: [Span<f64>; 4], scratch: &'l Lease<'_>) -> Self {
        let [inactive, active, generalized, gradient] = spans.map(|s| scratch.device(GPU0, s));
        Self {
            inactive,
            active,
            generalized,
            gradient,
        }
    }

    /// The tenants as [`fock::build`] fills them, for `m` orbitals and
    /// `count` pairs.
    pub(crate) fn parts(&mut self, m: usize, count: usize) -> Matrices<'_> {
        Matrices {
            inactive: part_mut(&mut self.inactive, 0, m * m),
            active: part_mut(&mut self.active, 0, m * m),
            generalized: part_mut(&mut self.generalized, 0, m * m),
            gradient: part_mut(&mut self.gradient, 0, count),
        }
    }
}

/// The host ends of [`active_space`]: the manager's slab, h_eff's and
/// the ERI's reads and the sigma's staging, pinned.
pub(super) struct HostEnds {
    pub(super) slab: Span<f64>,
    pub(super) h_eff: Span<f64>,
    pub(super) eri: Span<f64>,
    pub(super) sigma: Span<f64>,
}

/// The active-space integrals at `at` into `into` and H₀ into `sigma`,
/// over the manager's `tenants` and the host `ends` of `scratch`; the
/// core energy.
///
/// # Errors
/// The manager call's, a read's or the sigma's upload's failure.
pub(super) fn active_space(
    at: &Point<'_>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
    tenants: ActiveSpaceScratch<Span<f64>>,
    ends: HostEnds,
    sigma: &mut Sigma<'_>,
    into: &mut ActiveSpaceInto<'_>,
) -> Result<f64> {
    let (shared, a) = (at.shared, at.a);
    let mut slab = scratch.pinned(GPU0, ends.slab);
    let e_core = at.manager.active_space(
        &shared.dims.eri,
        &shared.basis,
        held,
        (at.h, at.c, at.m),
        (at.nc, a),
        shared.e_nuc,
        (&mut tenants.carve(scratch), &mut slab),
        into,
    )?;
    // H₀ into the sigma: (tu|vw) column-major is its row-major order,
    // by its 8-fold symmetry, and h_eff is symmetric.
    let on = held.gpu(GPU0).stream();
    let reads = on
        .download(scratch.pinned(GPU0, ends.h_eff), &into.h_eff)?
        .join(on.download(scratch.pinned(GPU0, ends.eri), &into.eri)?)?;
    let (h_h_eff, h_eri) = turn_read!(reads)?;
    let staging = scratch.pinned(GPU0, ends.sigma);
    drop(sigma.set_integrals(on, e_core, &h_h_eff[..a * a], &h_eri[..a.pow(4)], staging)?);
    Ok(e_core)
}

/// What [`right_hand_sides`] reads and fills past the point: the device
/// strings, the core energy and the integrals, γ and Γ, the Fock
/// build's matrices, the right-hand sides, the one-hot weights it sets,
/// and the RDMs', the Fock build's and the energy's scratch.
pub(super) struct Sides<'a, 'b, 'l> {
    pub(super) strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    pub(super) e_core: f64,
    pub(super) integrals: &'a ActiveSpaceInto<'b>,
    pub(super) gamma: &'a mut DeviceScratch<'l, f64>,
    pub(super) gamma2: &'a mut DeviceScratch<'l, f64>,
    pub(super) matrices: &'a mut Matrices<'b>,
    pub(super) rhs: &'a mut DeviceScratch<'l, f64>,
    pub(super) one_hot: &'a mut [f64],
    pub(super) rdm: DeviceScratch<'l, f64>,
    pub(super) fock: DeviceScratch<'l, f64>,
    pub(super) h_energy: PinnedScratch<'l, f64>,
}

/// The right-hand sides at `at` into `on`'s: g_I at root I's RDMs,
/// g^(IJ) at the pair's or every g_r at its root's (then g^(IJ), the last
/// column), then F at the weighted ones, H's, left in `on`'s γ, Γ and
/// matrices.
///
/// # Errors
/// An RDM launch's, the Fock build's, a copy's or
/// [`nac::transition_gradient`]'s failure.
pub(super) fn right_hand_sides(
    at: &Point<'_>,
    held: &mut Held<'_>,
    on: Sides<'_, '_, '_>,
) -> Status {
    let (shared, solves) = (at.shared, at.solves);
    let (m, a, nc, dim, count) = (at.m, at.a, at.nc, at.dim, at.count);
    let Sides {
        strings,
        e_core,
        integrals,
        gamma,
        gamma2,
        matrices,
        rhs,
        one_hot,
        rdm: mut rdm_scratch,
        fock: mut fock_scratch,
        mut h_energy,
    } = on;
    for column in 0..=solves {
        one_hot.fill(0.0);
        one_hot[if at.dynamic {
            column % at.roots
        } else {
            at.root
        }] = 1.0;
        let weights = [&one_hot[..], at.weights][usize::from(column == solves)];
        match at.pair.filter(|_| column + 1 == solves) {
            Some((bra, ket)) => rdm::trans_rdm12(
                held.gpu(GPU0),
                strings,
                CiLayout::Full,
                &part(&at.vectors, bra * dim, dim),
                &part(&at.vectors, ket * dim, dim),
                gamma,
                gamma2,
                &mut rdm_scratch,
            ),
            None => rdm::rdm12(
                held.gpu(GPU0),
                strings,
                CiLayout::Full,
                weights,
                &at.vectors,
                gamma,
                gamma2,
                &mut rdm_scratch,
            ),
        }?;
        (_, h_energy) = fock::build(
            at.manager,
            (&shared.dims.eri, &shared.basis),
            held,
            (at.h, at.c, m),
            (nc, a),
            (e_core, integrals),
            (part(&*gamma, 0, a * a), part(&*gamma2, 0, a.pow(4))),
            (&mut fock_scratch, h_energy),
            matrices,
        )?;
        match (column < solves, at.pair.filter(|_| column + 1 == solves)) {
            (true, None) => (held.gpu(GPU0).stream()).copy_device(
                &mut part_mut(rhs, column * count, count),
                &matrices.gradient,
            )?,
            (true, Some(_)) => nac::transition_gradient(
                held.gpu(GPU0),
                (m, nc),
                &part(&matrices.inactive, 0, m * m),
                &part(&matrices.gradient, 0, count),
                &mut part_mut(rhs, column * count, count),
            )?,
            (false, _) => (),
        }
    }
    Ok(())
}

/// The step's solves at `system` on `relaxed`, by `solves` from
/// `scratch`'s tenants, into `out`'s multipliers, mix, kept roots and
/// reports, at `at`'s extents.
///
/// # Errors
/// [`Solves::solve`]'s.
pub(super) fn solve(
    solves: Solves,
    scratch: &Lease<'_>,
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    system: &System<'_>,
    out: &mut CasscfResponseOutput,
    at: &Point<'_>,
) -> Status {
    let (count, block) = (at.count, at.dim * at.roots);
    solves.solve(
        scratch,
        held,
        relaxed,
        system,
        Into {
            z_o: &mut part_mut(&mut out.z_o, 0, count),
            z_c: &mut part_mut(&mut out.z_c, 0, block),
            theta: &mut out.theta,
            v: &mut out.mix,
            kept: Kept::new(out.roots.each_mut().map(|k| &mut k[..])),
            residuals: &mut out.residuals,
            products: &mut out.products,
        },
    )
}
