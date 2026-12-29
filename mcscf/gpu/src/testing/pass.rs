//! One derivative pass over [`water`](super::water)'s state-averaged point:
//! a functional's nuclear gradient at its multipliers, through
//! the CASSCF gradient's store, its pairs and one
//! `EriManager::gradient_stores` pass (`docs/casscf_gradient.md`, "The
//! store and the pairs"; `docs/nevpt2_gradient.md`, "The derivative
//! pass"), as `nac_device.rs` takes it over its own
//! point and the CASSCF's `df_gradient` over the step's. [`Pass::point`] builds
//! what the pass reads at the [`SaPoint`]: the active-space integrals,
//! γ_SA and Γ_SA by `fb_ci::rdm::rdm12` at the weights and the Fock by
//! `fock::build`, F^I the pass's. [`Pass::gradient`] then runs one
//! [`Functional`] at a caller's Z, z and Θ:
//!
//! - [`Functional::Adjoint`], `gradient::Tenants::with_adjoint` at a mix,
//!   ζ's pair matrix and an extra MO adjoint (h̄, Λ, X): a QD state's or a
//!   coupling numerator's h_PQ, the sums `fb_mrpt::nevpt2::lagrangian::Tenants::qd_lagrangian` leaves;
//! - [`Functional::Combination`], `gradient::Tenants::combination` at the
//!   pair coefficients P and a zero u: d^CAS's and d^PT2's, the
//!   multipliers `fb_mcscf::nac::Tenants::combination` leaves.
//!
//! The pass's D, W, three-center term and metric weight are contracted on
//! the host as the gradient steps do (`nac_device.rs`'s `total`), ω V_nn′
//! at ω = round(Σ mix), and a basis-motion matrix M, when given, adds the
//! CSF term `½ G[M]` (`overlap_half_gradient`).
//!
//! The pass's tenants open the step's gpu0 layout, where its manager calls
//! take them ([`Pass::new`] first), and the manager is made at
//! [`Pass::demands`]' least, the widened store's.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::fock::{self, Matrices};
use crate::gradient::{self, MoAdjoint};
use fb_basis::molecule::nuclear_repulsion_gradient;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Budget, DeviceBuf, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::testing::{download_at, upload_at};
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager, GradientInto};

use super::water::{SaPoint, Shared};

/// The functional one pass differentiates.
#[derive(Clone, Copy)]
pub enum Functional<'f> {
    /// `with_adjoint` at the mix, ζ's pair matrix (`ζ_sr` at `r + n s`)
    /// and the extra MO adjoint.
    Adjoint(&'f [f64], &'f [f64], &'f MoAdjoint<'f>),
    /// `combination` at the pair coefficients P, u zero.
    Combination(&'f [f64]),
}

/// The pass's tenants and buffers on gpu0, and its host store.
pub struct Pass {
    spans: Option<gradient::Spans>,
    /// h_eff, the active ERIs, ppaa and papa at the point.
    integrals: [DeviceBuf<f64>; 4],
    /// F^I, F^A, F and the packed gradient at γ_SA.
    matrices: [DeviceBuf<f64>; 4],
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    rdm: DeviceBuf<f64>,
    fock: DeviceBuf<f64>,
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
    d: DeviceBuf<f64>,
    w: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    store: Vec<f64>,
    partner: Vec<f64>,
    e_core: f64,
}

impl Pass {
    /// The manager's least for the pass: `gradient::adjoint_least`'s.
    pub fn demands<E>(s: &Shared<E>, n_gpus: usize) -> (usize, usize) {
        let w = &s.water;
        gradient::adjoint_least(&s.dims, &s.aux, (w.n_core + w.n_act, w.n_mo), n_gpus)
    }

    /// The pass's tenants opening `device` and `pinned`, which must be
    /// empty, for `roots` roots and `k` adjoints a pass ([`Pass::raw`]),
    /// and its buffers from `budget`.
    ///
    /// # Panics
    /// If `device` or `pinned` holds a tenant already.
    pub fn new<E>(
        s: &Shared<E>,
        budget: &Budget<'_>,
        (device, pinned): (&mut Layout, &mut Layout),
        (roots, k): (usize, usize),
    ) -> Result<Pass> {
        assert_eq!(
            (device.bytes(), pinned.bytes()),
            (0, 0),
            "the pass's tenants open the layout"
        );
        let w = &s.water;
        let (n, m, a, nc, q) = (s.dims.n_ao, w.n_mo, w.n_act, w.n_core, s.dims.n_aux);
        let (dim, count) = (s.dim(), s.count());
        gradient::adjoint_fits(
            &s.dims,
            &s.aux,
            (nc + a, m),
            budget.gpus(),
            (None, u64::MAX),
            k,
        )?;
        let spans = gradient::Spans::lagrangian(
            &s.dims,
            s.basis.natoms() as usize,
            (m, nc, a),
            (roots, dim),
            k,
        );
        let (d, p) = spans.gpu0();
        let _: Span<u8> = device.span(d);
        let _: Span<u8> = pinned.span(p);
        let dev = |len: usize| budget.device(0, len.max(1));
        let staging = [k * n * n, k * count, k * roots * dim, m * m]
            .into_iter()
            .max()
            .unwrap_or(1);
        Ok(Pass {
            spans: Some(spans),
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
            matrices: [m * m, m * m, m * m, count].map(dev),
            gamma: dev(a * a),
            gamma2: dev(a.pow(4)),
            rdm: dev(rdm::scratch_len(a, dim)),
            fock: dev(fock::scratch_len(n, m, a)),
            z_o: dev(k * count),
            z_c: dev(k * roots * dim),
            d: dev(k * n * n),
            w: dev(k * n * n),
            staging: Some(budget.pinned(0, staging)),
            store: vec![f64::NAN; k * q * m * m],
            partner: vec![f64::NAN; q * m * m],
            e_core: f64::NAN,
        })
    }

    /// The gradient's tenants carved from `lease`, once a body.
    ///
    /// # Panics
    /// If called a second time.
    pub fn carve<'a>(&mut self, lease: &'a Lease<'_>) -> Result<gradient::Tenants<'a>> {
        self.spans.take().expect("carved once").carve(lease)
    }

    /// What the pass reads at `p`: the active space, γ_SA and Γ_SA, and the
    /// Fock there.
    ///
    /// # Panics
    /// If the pass's staging is out, left so by a read that failed.
    pub fn point<E>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        p: &mut SaPoint<'_, '_, '_>,
    ) -> Result<()> {
        let w = &s.water;
        let (n, m, a, nc) = (s.dims.n_ao, w.n_mo, w.n_act, w.n_core);
        let nr = p.weights.len();
        let dim = s.dim();
        let [h_eff, eri, ppaa, papa] = &mut self.integrals;
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(h_eff, 0, a * a),
            eri: part_mut(eri, 0, a.pow(4)),
            ppaa: part_mut(ppaa, 0, m * m * a * a),
            papa: part_mut(papa, 0, m * m * a * a),
        };
        self.e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (p.h_ao, p.c, m),
            (nc, a),
            w.e_nuc,
            (&mut *p.work, &mut *p.slab),
            &mut into,
        )?;
        let len = self.rdm.len();
        rdm::rdm12(
            held.gpu(0),
            p.sets,
            CiLayout::Full,
            p.weights,
            &part(&p.roots, 0, nr * dim),
            &mut part_mut(&mut self.gamma, 0, a * a),
            &mut part_mut(&mut self.gamma2, 0, a.pow(4)),
            &mut part_mut(&mut self.rdm, 0, len),
        )?;
        let [inactive, active, generalized, gradient] = &mut self.matrices;
        let mut matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, s.count()),
        };
        let staging = self.staging.take().expect("the staging is home");
        let (_, staging) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (p.h_ao, part(&p.c, 0, n * m), m),
            (nc, a),
            (self.e_core, &into),
            (part(&self.gamma, 0, a * a), part(&self.gamma2, 0, a.pow(4))),
            (&mut self.fock, staging),
            &mut matrices,
        )?;
        self.staging = Some(staging);
        Ok(())
    }

    /// E_core and the active-space integrals at the point, as
    /// `nac::Tenants::combination` takes them.
    pub fn space<E>(&mut self, s: &Shared<E>) -> (f64, ActiveSpaceInto<'_>) {
        let (a, m) = (s.water.n_act, s.water.n_mo);
        let [h_eff, eri, ppaa, papa] = &mut self.integrals;
        (
            self.e_core,
            ActiveSpaceInto {
                h_eff: part_mut(h_eff, 0, a * a),
                eri: part_mut(eri, 0, a.pow(4)),
                ppaa: part_mut(ppaa, 0, m * m * a * a),
                papa: part_mut(papa, 0, m * m * a * a),
            },
        )
    }

    /// `functional`'s nuclear gradient at the multipliers `(z_o, z_c,
    /// theta)` on the host (Θ every pair r < s), plus ½ G\[`motion`\] for a
    /// basis-motion matrix (`n_ao²`, column-major): `n_atom × 3`.
    #[allow(
        clippy::too_many_arguments,
        reason = "the pass's tenants, the point, the functional and its multipliers"
    )]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    pub fn gradient<E>(
        &mut self,
        tenants: &mut gradient::Tenants<'_>,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        p: &SaPoint<'_, '_, '_>,
        functional: Functional<'_>,
        (z_o, z_c, theta): (&[f64], &[f64], &[f64]),
        motion: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        let w = &s.water;
        let (n, m, a, nc, q) = (s.dims.n_ao, w.n_mo, w.n_act, w.n_core, s.dims.n_aux);
        let n_atom = s.basis.natoms() as usize;
        let o = nc + a;
        let nr = p.weights.len();
        let roots = nr * s.dim();
        upload(held, &mut self.staging, z_o, &mut self.z_o)?;
        upload(held, &mut self.staging, z_c, &mut self.z_c)?;
        let mut three_center = vec![f64::NAN; 3 * n_atom];
        let mut w_pq = vec![f64::NAN; q * q];
        let into = GradientInto {
            three_center: &mut three_center,
            w: &mut w_pq,
            exchange: None,
        };
        let multipliers = (
            part(&self.z_o, 0, z_o.len()),
            part(&self.z_c, 0, roots),
            theta,
        );
        let fock = (
            part(&self.matrices[0], 0, m * m),
            part(&self.integrals[2], 0, m * m * a * a),
            part(&self.integrals[3], 0, m * m * a * a),
        );
        let solution = (p.sets, part(&p.roots, 0, roots), p.weights);
        let (mut d, mut w_ao) = (
            part_mut(&mut self.d, 0, n * n),
            part_mut(&mut self.w, 0, n * n),
        );
        let zero = vec![0.0; nr];
        let omega = match functional {
            Functional::Adjoint(mix, pairs, extra) => {
                tenants.with_adjoint(
                    manager,
                    (&s.dims, (&s.basis, &s.aux)),
                    held,
                    (p.c, m),
                    (nc, a),
                    solution,
                    (mix, Some(pairs)),
                    multipliers,
                    fock,
                    extra,
                    (&mut self.store[..], &mut self.partner[..]),
                    (&mut d, &mut w_ao),
                    into,
                )?;
                mix.iter().sum::<f64>().round()
            }
            Functional::Combination(pairs) => {
                let len = q * o * m;
                tenants.combination(
                    manager,
                    (&s.dims, (&s.basis, &s.aux)),
                    held,
                    (p.c, m),
                    (nc, a),
                    solution,
                    (pairs, &zero),
                    multipliers,
                    fock,
                    (&mut self.store[..len], &mut self.partner[..len]),
                    (&mut d, &mut w_ao),
                    into,
                )?;
                0.0
            }
        };
        let d = download(held, &mut self.staging, &self.d, n * n)?;
        let w_ao = download(held, &mut self.staging, &self.w, n * n)?;

        // Every term contracted on the host, as the gradient steps do.
        let molecule = &w.molecule;
        let charges = fb_integrals_host::v_potential_en::point_charges(molecule);
        let metric = fb_integrals_host::df_metric_gradient::metric_gradient(&s.aux, &w_pq);
        let overlap = fb_integrals_host::s_overlap_gradient::overlap_gradient(&s.basis, &w_ao);
        let kinetic = fb_integrals_host::t_kinetic_gradient::kinetic_gradient(&s.basis, &d);
        let potential = fb_integrals_host::v_potential_en_gradient::potential_en_gradient(
            &s.basis, &charges, &d,
        );
        let nuclear = nuclear_repulsion_gradient(molecule);
        let csf = motion.map(|motion| {
            fb_integrals_host::s_overlap_gradient::overlap_half_gradient(&s.basis, motion)
        });
        Ok((0..kinetic.len())
            .map(|i| {
                kinetic[i] + potential[i] - overlap[i]
                    + three_center[i]
                    + metric[i]
                    + omega * nuclear[i]
                    + csf.as_ref().map_or(0.0, |c| 0.5 * c[i])
            })
            .collect())
    }
}

impl Pass {
    /// The host's store and partner, as the last pass left them: the
    /// stores' host parts one after the other, then the partner's.
    pub fn host(&self) -> (&[f64], &[f64]) {
        (&self.store, &self.partner)
    }

    /// Each of `adjoints`' raw pieces, `[three_center, D, W, W_PQ]`, one
    /// `with_adjoint` call an adjoint, or where `together` one
    /// `with_adjoints` call of them all, its store's and partner's device
    /// parts the two given (`None` all on the host) and their host parts
    /// the rest of [`Pass::host`]'s: an adjoint is its mix, ζ's pair
    /// matrix, its extra MO adjoint and its `(z_o, z_c, Θ)` on the host;
    /// F^I, ppaa and papa the point's own.
    #[allow(
        clippy::type_complexity,
        reason = "an adjoint's with_adjoint arguments"
    )]
    #[allow(clippy::too_many_lines, reason = "the two ways, side by side")]
    pub fn raw<E>(
        &mut self,
        tenants: &mut gradient::Tenants<'_>,
        (s, manager, held): (&Shared<E>, &EriManager, &mut Held<'_>),
        p: &SaPoint<'_, '_, '_>,
        adjoints: &[(&[f64], &[f64], &MoAdjoint<'_>, (&[f64], &[f64], &[f64]))],
        together: Option<(Option<PartMut<'_, f64>>, Option<PartMut<'_, f64>>)>,
    ) -> Result<Vec<[Vec<f64>; 4]>> {
        let w = &s.water;
        let (n, m, a, nc, q) = (s.dims.n_ao, w.n_mo, w.n_act, w.n_core, s.dims.n_aux);
        let (k, n2, count) = (adjoints.len(), n * n, s.count());
        let terms = 3 * s.basis.natoms() as usize;
        let roots = p.weights.len() * s.dim();
        let z_o: Vec<f64> = adjoints
            .iter()
            .flat_map(|x| x.3.0.iter().copied())
            .collect();
        let z_c: Vec<f64> = adjoints
            .iter()
            .flat_map(|x| x.3.1.iter().copied())
            .collect();
        upload(held, &mut self.staging, &z_o, &mut self.z_o)?;
        upload(held, &mut self.staging, &z_c, &mut self.z_c)?;
        let mut three_center = vec![f64::NAN; k * terms];
        let mut w_pq = vec![f64::NAN; k * q * q];
        let fock = (
            part(&p.fock.inactive, 0, m * m),
            p.ppaa_papa.0,
            p.ppaa_papa.1,
        );
        let solution = (p.sets, part(&p.roots, 0, roots), p.weights);
        let at = (&s.dims, (&s.basis, &s.aux));
        let theirs: Vec<_> = (adjoints.iter().enumerate())
            .map(|(j, (mix, pairs, extra, (_, _, theta)))| {
                let z = (
                    part(&self.z_o, j * count, count),
                    part(&self.z_c, j * roots, roots),
                    *theta,
                );
                ((*mix, Some(*pairs)), z, *extra)
            })
            .collect();
        let big = q * m * m;
        match together {
            Some((store, partner)) => {
                let on = partner.as_ref().map_or(0, DeviceSlice::len);
                tenants.with_adjoints(
                    manager,
                    at,
                    held,
                    (p.c, m),
                    (nc, a),
                    solution,
                    &theirs,
                    fock,
                    (
                        (store, &mut self.store[..k * (big - on)]),
                        (partner, &mut self.partner[..big - on]),
                    ),
                    (
                        &mut part_mut(&mut self.d, 0, k * n2),
                        &mut part_mut(&mut self.w, 0, k * n2),
                    ),
                    GradientInto {
                        three_center: &mut three_center,
                        w: &mut w_pq,
                        exchange: None,
                    },
                )?;
            }
            None => {
                let each = (theirs.iter().enumerate())
                    .zip(three_center.chunks_exact_mut(terms))
                    .zip(w_pq.chunks_exact_mut(q * q));
                for (((j, (functional, z, extra)), three_center), w_pq) in each {
                    tenants.with_adjoint(
                        manager,
                        at,
                        held,
                        (p.c, m),
                        (nc, a),
                        solution,
                        *functional,
                        *z,
                        fock,
                        extra,
                        (&mut self.store[..big], &mut self.partner[..]),
                        (
                            &mut part_mut(&mut self.d, j * n2, n2),
                            &mut part_mut(&mut self.w, j * n2, n2),
                        ),
                        GradientInto {
                            three_center,
                            w: w_pq,
                            exchange: None,
                        },
                    )?;
                }
            }
        }
        let d = download(held, &mut self.staging, &self.d, k * n2)?;
        let w_ao = download(held, &mut self.staging, &self.w, k * n2)?;
        Ok((0..k)
            .map(|j| {
                [
                    three_center[j * terms..(j + 1) * terms].to_vec(),
                    d[j * n2..(j + 1) * n2].to_vec(),
                    w_ao[j * n2..(j + 1) * n2].to_vec(),
                    w_pq[j * q * q..(j + 1) * q * q].to_vec(),
                ]
            })
            .collect())
    }
}

/// `host` into the head of `device` through `staging`.
///
/// # Panics
/// If `staging` is empty.
pub fn upload(
    held: &mut Held<'_>,
    staging: &mut Option<PinnedBuf<f64>>,
    host: &[f64],
    device: &mut DeviceBuf<f64>,
) -> Result<()> {
    let end = staging.take().expect("the staging is home");
    *staging = Some(upload_at(held.gpu(0).stream(), host, device, 0, end)?);
    Ok(())
}

/// The head `len` of `device` down through `staging`.
///
/// # Panics
/// If `staging` is empty.
pub fn download(
    held: &mut Held<'_>,
    staging: &mut Option<PinnedBuf<f64>>,
    device: &DeviceBuf<f64>,
    len: usize,
) -> Result<Vec<f64>> {
    let end = staging.take().expect("the staging is home");
    let (got, end) = download_at(held.gpu(0).stream(), device, (0, len), end)?;
    *staging = Some(end);
    Ok(got)
}

/// The head `len` of a device part down through `staging`.
///
/// # Panics
/// If `staging` is empty.
pub fn download_part(
    held: &mut Held<'_>,
    staging: &mut Option<PinnedBuf<f64>>,
    from: &fb_core_gpu::device::Part<'_, f64>,
    len: usize,
) -> Result<Vec<f64>> {
    let end = staging.take().expect("the staging is home");
    let (got, end) = download_at(held.gpu(0).stream(), from, (0, len), end)?;
    *staging = Some(end);
    Ok(got)
}
