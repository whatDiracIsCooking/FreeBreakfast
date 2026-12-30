//! `nevpt2_hessian_response`'s first stage, the point ([`Body::point`]):
//! the strings, a sigma, h and B over every orbital, the active-space
//! integrals, γ and Γ, the Fock matrices and the first derivatives, kept
//! in a [`Point`] for the stages after.

use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSpans};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch, Span};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch};
use fb_mcscf::fock::{self, Matrices};

use super::super::first_derivatives;
use super::super::tenants::up;
use super::Body;
use crate::steps::GPU0;
use crate::steps::nevpt2::response::tenants::integrals;

/// The point's spans of the step's layout.
pub(super) struct Spans {
    pub(super) strings: StringSpans,
    pub(super) sigma: SigmaSpans,
    /// h C, h_MO and B_MO.
    pub(super) point: [Span<f64>; 3],
    /// B's host end.
    pub(super) h_b: Span<f64>,
    /// h_eff, the active ERIs, ppaa and papa.
    pub(super) integrals: [Span<f64>; 4],
    pub(super) h_slab: Span<f64>,
    pub(super) active_space: ActiveSpaceScratch<Span<f64>>,
    /// γ, Γ and the RDMs' scratch.
    pub(super) rdms: [Span<f64>; 3],
    /// F^I, F^A, F and the packed gradient.
    pub(super) matrices: [Span<f64>; 4],
    pub(super) fock: Span<f64>,
    pub(super) h_energy: Span<f64>,
    /// M¹, S^x, h^x and V^x on the host.
    pub(super) h_first: [Span<f64>; 4],
    pub(super) m1: Span<f64>,
}

/// What of the point no later stage writes.
pub(super) struct Fixed<'a> {
    strings: (DeviceStringSet<'a>, Option<DeviceStringSet<'a>>),
    h_mo: DeviceScratch<'a, f64>,
    b_mo: DeviceScratch<'a, f64>,
    /// The core energy at C.
    pub(super) e_core: f64,
    /// S^x on the host, every Cartesian's AO blocks.
    pub(super) s_x: PinnedScratch<'a, f64>,
    /// h^x on the host, the same.
    pub(super) h_x: PinnedScratch<'a, f64>,
    m1: DeviceScratch<'a, f64>,
}

impl<'a> Fixed<'a> {
    /// The α strings and the β ones, α's again where they are the same.
    pub(super) fn strings(&self) -> (&DeviceStringSet<'a>, &DeviceStringSet<'a>) {
        (
            &self.strings.0,
            self.strings.1.as_ref().unwrap_or(&self.strings.0),
        )
    }

    /// h and B over every orbital, `m2` and `qm2` long.
    pub(super) fn point_mo(&self, m2: usize, qm2: usize) -> (Part<'_, f64>, Part<'_, f64>) {
        (part(&self.h_mo, 0, m2), part(&self.b_mo, 0, qm2))
    }

    /// M¹ on gpu0 over `q` aux functions.
    pub(super) fn m1(&self, q: usize) -> Part<'_, f64> {
        part(&self.m1, 0, 3 * q * q)
    }
}

/// The point's tenants, the stage's result.
pub(super) struct Point<'a> {
    pub(super) fixed: Fixed<'a>,
    pub(super) sigma: Sigma<'a>,
    /// B's host end, home between two copies.
    pub(super) b_end: Option<PinnedScratch<'a, f64>>,
    /// h_eff, the active ERIs, ppaa and papa ([`active`]'s).
    pub(super) integrals: [DeviceScratch<'a, f64>; 4],
    /// γ, Γ and the RDMs' scratch.
    pub(super) rdms: [DeviceScratch<'a, f64>; 3],
    /// F^I, F^A, F and the packed gradient ([`fock_matrices`]').
    pub(super) matrices: [DeviceScratch<'a, f64>; 4],
}

/// The active-space integrals over `integrals`, `a` active orbitals of
/// orbital blocks `m2` long.
pub(super) fn active<'s>(
    integrals: &'s mut [DeviceScratch<'_, f64>; 4],
    a: usize,
    m2: usize,
) -> ActiveSpaceInto<'s> {
    let [h_eff, eri_aa, ppaa, papa] = integrals;
    ActiveSpaceInto {
        h_eff: part_mut(h_eff, 0, a * a),
        eri: part_mut(eri_aa, 0, a.pow(4)),
        ppaa: part_mut(ppaa, 0, m2 * a * a),
        papa: part_mut(papa, 0, m2 * a * a),
    }
}

/// The Fock matrices over `matrices`, orbital blocks `m2` long and the
/// packed gradient `count`.
pub(super) fn fock_matrices<'s>(
    matrices: &'s mut [DeviceScratch<'_, f64>; 4],
    m2: usize,
    count: usize,
) -> Matrices<'s> {
    let [inactive, active, generalized, g_packed] = matrices;
    Matrices {
        inactive: part_mut(inactive, 0, m2),
        active: part_mut(active, 0, m2),
        generalized: part_mut(generalized, 0, m2),
        gradient: part_mut(g_packed, 0, count),
    }
}

impl<'a> Body<'_, 'a> {
    /// The point: h and B over every orbital, the active-space integrals,
    /// γ and Γ at the weights, the Fock matrices, and the first
    /// derivatives' host arrays with M¹ on gpu0.
    ///
    /// # Errors
    /// The strings' uploads', the transforms', the RDMs', the Fock
    /// build's and M¹'s upload's.
    pub(super) fn point(&mut self, held: &mut Held<'_>, spans: Spans) -> Result<Point<'a>> {
        let r = self.r;
        let (shared, scratch, dims) = (r.shared, r.scratch, &r.shared.dims);
        let (n, q, a, nc) = (r.lens.n, r.lens.q, r.lens.a, r.lens.nc);
        let (m, m2, count) = (n, r.lens.m2, r.lens.count);
        let (manager, h, c) = (r.manager, r.h, r.c);
        let dev = |span| scratch.device(GPU0, span);

        let stage = scope!(info, "point");
        let strings = (spans.strings).carve(held.gpu(GPU0).stream(), r.sets, scratch)?;
        let sigma = spans.sigma.carve(scratch, GPU0);
        let [mut hc, mut h_mo, mut b_mo] = spans.point.map(dev);
        let b_end = Some(integrals(
            manager,
            (&dims.eri, &shared.basis),
            held,
            (h, c, n),
            (
                &mut hc,
                &mut h_mo,
                &mut b_mo,
                scratch.pinned(GPU0, spans.h_b),
            ),
        )?);
        let mut active_integrals = spans.integrals.map(dev);
        let mut into = active(&mut active_integrals, a, m2);
        let mut slab = scratch.pinned(GPU0, spans.h_slab);
        let e_core = manager.active_space(
            &dims.eri,
            &shared.basis,
            held,
            (h, c, m),
            (nc, a),
            shared.e_nuc,
            (&mut spans.active_space.carve(scratch), &mut slab),
            &mut into,
        )?;
        let mut rdms = spans.rdms.map(dev);
        let [gamma, gamma2, rdm_scratch] = &mut rdms;
        fb_ci::rdm::rdm12(
            held.gpu(GPU0),
            (&strings.0, strings.1.as_ref().unwrap_or(&strings.0)),
            CiLayout::Full,
            r.weights,
            &r.vector,
            gamma,
            gamma2,
            rdm_scratch,
        )?;
        let mut fock_tenants = spans.matrices.map(dev);
        let mut matrices = fock_matrices(&mut fock_tenants, m2, count);
        let _ = fock::build(
            manager,
            (&dims.eri, &shared.basis),
            held,
            (h, c, m),
            (nc, a),
            (e_core, &into),
            (part(&*gamma, 0, a * a), part(&*gamma2, 0, a.pow(4))),
            (&mut dev(spans.fock), scratch.pinned(GPU0, spans.h_energy)),
            &mut matrices,
        )?;
        let [mut h_m1, mut s_x, mut h_x, mut v_x] = spans.h_first.map(|s| scratch.pinned(GPU0, s));
        first_derivatives(
            shared,
            r.aux,
            r.store,
            (&mut h_m1, &mut s_x, &mut h_x, &mut v_x),
        );
        let mut m1 = dev(spans.m1);
        let _ = up(held, h_m1, 3 * q * q, &mut m1)?;
        drop(stage);
        Ok(Point {
            fixed: Fixed {
                strings,
                h_mo,
                b_mo,
                e_core,
                s_x,
                h_x,
                m1,
            },
            sigma,
            b_end,
            integrals: active_integrals,
            rdms,
            matrices: fock_tenants,
        })
    }
}
