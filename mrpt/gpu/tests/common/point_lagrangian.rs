//! The single-state SC or PC Lagrangian at a one-root reference point
//! (`docs/nevpt2_gradient.md`, "The single-state Lagrangian"), and
//! the derivative pass and the host's sum a nuclear gradient takes from
//! it.
//!
//! - **The Lagrangian** ([`PointLagrangian::run`]), as `nevpt2_response`
//!   builds it (its stage 3): `nevpt2::lagrangian::Tenants::lagrangian_rows`
//!   over the contraction's class walk backwards
//!   (`sc_adjoint::class_energies_adjoint`, or [`PointLagrangian::under`]
//!   PC's `pc_adjoint::class_energies_adjoint` at its floor, over the
//!   streamed blocks onto Λ's host rows), B on its host end
//!   (the point's `host_b`, copied into a pinned end of its own), H̃ the point's, at
//!   `zvector::response_tolerance_for` [`water::TOLERANCE`], the Z-vector
//!   to [`water::TOLERANCE`]. It leaves z^c, the multipliers (Z, z) and
//!   the extra MO adjoint (h̄, Λ, X) on the host ([`Multipliers`]), with
//!   the library's report: the class energies, the Z-vector's residual
//!   and the gate's six blocks.
//! - **The pass** ([`pass`]), `gradient::Tenants::with_adjoint` at a mix,
//!   ζ's pair matrix, Z, z, Θ and the extra MO adjoint: D, W, the
//!   three-center term and the metric weight W_PQ ([`Passed`]).
//! - **The sum** ([`sum`]), `fb_integrals_host::df_gradient`'s
//!   one-electron terms at D and W, its two-electron term at the pass's
//!   three-center term and W_PQ, and their total, as the CASSCF's
//!   `gradient` sums them.
//!
//! The pass and the sum are `nevpt2_reference`'s gradient's too.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use crate::common::nevpt2_water::Shape as _;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Budget, DeviceBuf, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{ActiveSpaceScratch, EriDims, EriManager, GradientInto};
use fb_integrals_host::df_gradient::{one_electron_terms, sum as sum_terms, two_electron_term};
use fb_mcscf::gradient::{self, MoAdjoint};
use fb_mrpt::nevpt2::lagrangian::{Lagrangian, Spans};
use fb_mrpt::nevpt2::sc::{ClassEnergies, ClassEnergy};
use fb_mrpt::nevpt2::{pc_adjoint, sc_adjoint};

use super::nevpt2_water::{self as water, BATCH, Contraction, SaPoint, Shared};
use super::pass::{download, upload};

/// The Lagrangian's tenants and its sums' h̄ and X on gpu0.
pub(crate) struct PointLagrangian {
    spans: Option<Spans>,
    /// The gate's active-space scratch, which the streamed layout is lent.
    active: Option<ActiveSpaceScratch<Span<f64>>>,
    /// B's pinned host end, the walk's fetches' by value.
    b: Option<Span<f64>>,
    h_bar: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    /// The walk's contraction and PC's floor.
    contraction: (Contraction, f64),
    /// PC's eigensolver statuses, host and device.
    info: (Option<PinnedBuf<i32>>, DeviceBuf<i32>),
}

/// What [`PointLagrangian::run`] leaves on the host: z^c (`n_mo²`
/// column-major), Z over the packed pairs, z in the root's full layout,
/// h̄ (`n_mo²`), Λ (`n_aux n_mo²`, B's layout) and X (`n_mo²`), and the
/// library's report.
pub(crate) struct Multipliers {
    pub zc: Vec<f64>,
    pub z_o: Vec<f64>,
    pub z_c: Vec<f64>,
    pub h_bar: Vec<f64>,
    pub lambda: Vec<f64>,
    pub x: Vec<f64>,
    pub report: Lagrangian,
}

impl Multipliers {
    /// The extra MO adjoint, as the pass takes it.
    pub(crate) fn adjoint(&self) -> MoAdjoint<'_> {
        MoAdjoint {
            h_bar: &self.h_bar,
            lambda: ([None, None], &self.lambda),
            x: &self.x,
        }
    }
}

impl PointLagrangian {
    /// The tenants after what `device` and `pinned` hold, the streamed
    /// layout at one root with SC's walk backwards at its whole extent,
    /// and the buffers from `budget`. The manager's demands are
    /// [`water::Cas::demands`]'.
    ///
    /// # Errors
    /// The walk's sizing's and `Spans::streamed`'s.
    pub(crate) fn new<E>(
        s: &Shared<E>,
        budget: &Budget<'_>,
        layouts: (&mut Layout, &mut Layout),
    ) -> Result<Self> {
        Self::under(s, budget, layouts, (Contraction::Sc, 0.0))
    }

    /// [`PointLagrangian::new`]'s under `contraction`'s walk, PC's at
    /// `floor` (of each metric's largest eigenvalue; 0 is the energy's
    /// round-off cut).
    ///
    /// # Errors
    /// [`PointLagrangian::new`]'s.
    pub(crate) fn under<E>(
        s: &Shared<E>,
        budget: &Budget<'_>,
        (device, pinned): (&mut Layout, &mut Layout),
        contraction: (Contraction, f64),
    ) -> Result<Self> {
        let f = s.functional();
        let m = f.n_mo();
        let walk = match contraction.0 {
            Contraction::Sc => sc_adjoint::class_energies_adjoint_scratch(&f.counts, BATCH)?,
            Contraction::Pc => {
                pc_adjoint::class_energies_adjoint_scratch(&f.counts, BATCH, s.lwork)?
            }
        };
        let spans = Spans::streamed(
            device,
            pinned,
            &f,
            ((&s.alpha, &s.beta), Parity::None),
            (&s.dims, 1),
            walk,
            (1, true),
            false,
        )?;
        let active = EriManager::active_space_scratch(device, &s.dims, (m, f.counts.act));
        Ok(Self {
            spans: Some(spans),
            active: Some(active),
            b: Some(pinned.span(f.counts.aux * m * m)),
            h_bar: budget.device(0, m * m),
            x: budget.device(0, m * m),
            contraction,
            info: (Some(budget.pinned(0, 1)), budget.device(0, 1)),
        })
    }

    /// The Lagrangian at the one-root point `p` (the module's doc),
    /// its tenants carved from `lease` once.
    ///
    /// # Errors
    /// `lagrangian_rows`' (a Z-vector past its tolerance and a gate block
    /// past 1e-8 among them) and a read's.
    ///
    /// # Panics
    /// If it runs twice.
    pub(crate) fn run<E>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        lease: &Lease<'_>,
        p: &mut SaPoint<'_, '_, '_>,
    ) -> Result<Multipliers> {
        let f = s.functional();
        let (m, q, dim, count) = (f.n_mo(), f.counts.aux, s.dim(), s.count());
        let counts = f.counts;
        let active = self.active.take().expect("laid out once").carve(lease);
        let mut tenants = (self.spans.take().expect("laid out once")).carve_lent(lease, active);
        let (mut zc, mut z_o, mut z_c) = (vec![0.0; m * m], vec![0.0; count], vec![0.0; dim]);
        let mut lambda = vec![0.0; q * m * m];
        let mut b = Some(lease.pinned(0, self.b.take().expect("laid out once")));
        b.as_mut().expect("made").copy_from_slice(p.host_b);
        let (contraction, floor) = self.contraction;
        let (host_info, info) = (&mut self.info.0, &mut self.info.1);
        let report = tenants.lagrangian_rows(
            manager,
            (&s.dims, &s.basis),
            held,
            (p.c, p.h_ao, p.h_mo, &mut b),
            (p.sets, (part(&p.roots, 0, dim), Parity::None)),
            |gpu, built, source, bars, target, host, scratch| match contraction {
                Contraction::Sc => sc_adjoint::class_energies_adjoint(
                    gpu,
                    &counts,
                    source,
                    &built.inputs(),
                    BATCH,
                    bars,
                    target,
                    host,
                    scratch,
                ),
                Contraction::Pc => pc_adjoint::class_energies_adjoint(
                    gpu,
                    &counts,
                    source,
                    &built.inputs(),
                    BATCH,
                    floor,
                    bars,
                    target,
                    host,
                    host_info,
                    scratch,
                    info,
                )
                .map(|e| ClassEnergies {
                    classes: e.classes.map(|c| ClassEnergy {
                        norm: 0.0,
                        energy: c.energy,
                        amplitudes: Vec::new(),
                    }),
                    total: e.total,
                }),
            },
            (&mut *p.relaxed, &p.gradient, &p.diagonal, water::TOLERANCE),
            (
                &mut part_mut(&mut self.h_bar, 0, m * m),
                &mut lambda[..],
                &mut part_mut(&mut self.x, 0, m * m),
            ),
            (&mut zc, &mut z_o, &mut z_c),
        )?;
        Ok(Multipliers {
            zc,
            z_o,
            z_c,
            h_bar: download(held, p.staging, &self.h_bar, m * m)?,
            lambda,
            x: download(held, p.staging, &self.x, m * m)?,
            report,
        })
    }
}

/// The pass's results on the host: D and W (`n_ao²`), the three-center
/// term (`n_atom × 3`) and W_PQ (`n_aux²`).
pub(crate) struct Passed {
    pub d: Vec<f64>,
    pub w: Vec<f64>,
    pub three_center: Vec<f64>,
    pub w_pq: Vec<f64>,
}

/// The derivative pass at the multipliers: `with_adjoint` over the
/// orbitals `c` (`n_ao × m`) at `(nc, a)`, the roots `vectors` at
/// `weights` on `sets`, the point's F^I, ppaa and papa (`fock`), at the
/// mix, ζ's pair matrix (none at one root), Z, z and Θ, and the extra MO
/// adjoint; Z and z up through `staging` into `on_gpu`'s first two, D
/// and W into its last two and down.
///
/// # Errors
/// `with_adjoint`'s, an upload's or a read's.
#[expect(clippy::too_many_arguments, reason = "the pass's inputs and tenants")]
#[expect(
    clippy::type_complexity,
    reason = "the solution and the multipliers, as with_adjoint takes them"
)]
pub(crate) fn pass(
    (manager, held): (&EriManager, &mut Held<'_>),
    tenants: &mut gradient::Tenants<'_>,
    (dims, basis, aux): (&EriDims, &BasisSet, &BasisSet),
    ((c, m), (nc, a)): ((Part<'_, f64>, usize), (usize, usize)),
    (sets, vectors, weights): (
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        Part<'_, f64>,
        &[f64],
    ),
    fock: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    ((mix, pairs), (z_o, z_c, theta), adjoint): (
        (&[f64], Option<&[f64]>),
        (&[f64], &[f64], &[f64]),
        &MoAdjoint<'_>,
    ),
    on_gpu: [&mut DeviceBuf<f64>; 4],
    staging: &mut Option<PinnedBuf<f64>>,
) -> Result<Passed> {
    let (n, q) = (dims.n_ao, dims.n_aux);
    let [on_z_o, on_z_c, d, w] = on_gpu;
    upload(held, staging, z_o, on_z_o)?;
    upload(held, staging, z_c, on_z_c)?;
    let (mut store, mut partner) = (vec![f64::NAN; q * m * m], vec![f64::NAN; q * m * m]);
    let mut three_center = vec![f64::NAN; 3 * basis.natoms() as usize];
    let mut w_pq = vec![f64::NAN; q * q];
    tenants.with_adjoint(
        manager,
        (dims, (basis, aux)),
        held,
        (c, m),
        (nc, a),
        (sets, vectors, weights),
        (mix, pairs),
        (
            part(on_z_o, 0, z_o.len()),
            part(on_z_c, 0, z_c.len()),
            theta,
        ),
        fock,
        adjoint,
        (&mut store, &mut partner),
        (&mut part_mut(d, 0, n * n), &mut part_mut(w, 0, n * n)),
        GradientInto {
            three_center: &mut three_center,
            w: &mut w_pq,
            exchange: None,
        },
    )?;
    Ok(Passed {
        d: download(held, staging, d, n * n)?,
        w: download(held, staging, w, n * n)?,
        three_center,
        w_pq,
    })
}

/// The sum: `fb_integrals_host::df_gradient`'s one-electron terms at D
/// and W over `basis` and `molecule`, its two-electron term over `aux` at
/// the pass's three-center term and W_PQ, and the total of the five,
/// `n_atom × 3`, as the CASSCF's `gradient` takes it.
pub(crate) fn sum(
    (basis, aux, molecule): (&BasisSet, &BasisSet, &Molecule),
    p: &Passed,
) -> Vec<f64> {
    let [kinetic, potential, overlap, nuclear] = one_electron_terms(basis, molecule, &p.d, &p.w);
    let two_electron = two_electron_term(aux, None, &p.three_center, &p.w_pq);
    let terms = [
        Some(kinetic.as_slice()),
        Some(&potential),
        Some(&overlap),
        Some(&two_electron),
        Some(&nuclear),
    ];
    let mut total = vec![0.0; kinetic.len()];
    sum_terms(&terms, &mut total, None);
    total
}
