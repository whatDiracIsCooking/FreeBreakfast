//! The batches' probe's reads and tenants ([`Of`], [`Fixed`], [`Loose`]):
//! the step's own layout carved, and the tangents, the product and the
//! rotation terms of one width of batch through them ([`Of::at_width`]).

use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, Part, part};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::EriManager;
use fb_mcscf::derivative;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::functional::Functional;
use fb_mrpt::nevpt2::hessian::{Coordinates, WSource};
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;

use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::casscf::hessian::response::CasscfHessianResponseOutput;
use crate::steps::nevpt2::hessian::batches::Loop;
use crate::steps::nevpt2::hessian::coordinates::{
    self, Cartesian, Fitted, Found, Scratch, Stacks, stacks,
};
use crate::steps::nevpt2::hessian::pc_batches::pc_product;
use crate::steps::nevpt2::hessian::product::{At, DegenerateTenants, Pc, Run};
use crate::steps::nevpt2::hessian::sc_batches::sc_product;
use crate::steps::nevpt2::hessian::tenants::{Tenants, WEIGHTS, copy_up, up};
use crate::steps::nevpt2::hessian::terms::{Turn, turned};
use crate::steps::nevpt2::response::tenants::integrals;

/// What the probe reads, and its lengths.
pub(super) struct Of<'s> {
    pub(super) sets: &'s (StringSet, StringSet),
    pub(super) shared: &'s Shared,
    pub(super) aux: &'s BasisSet,
    pub(super) f: &'s Functional,
    pub(super) manager: &'s EriManager,
    pub(super) pairs: &'s Pairs,
    pub(super) pc: Option<Pc>,
    pub(super) rows: &'s Coordinates,
    pub(super) keyed: bool,
    pub(super) h: Part<'s, f64>,
    pub(super) c: Part<'s, f64>,
    pub(super) vectors: Part<'s, f64>,
    pub(super) count: usize,
    pub(super) x: usize,
    pub(super) m2: usize,
    pub(super) qm2: usize,
}

/// The point and the columns, no width writing them.
pub(super) struct Fixed<'a> {
    pub(super) strings: (DeviceStringSet<'a>, Option<DeviceStringSet<'a>>),
    pub(super) h_mo: DeviceScratch<'a, f64>,
    pub(super) b_mo: DeviceScratch<'a, f64>,
    /// M¹'s host end, until it is up.
    pub(super) h_m1: Option<PinnedScratch<'a, f64>>,
    /// S^x, h^x and V^x on the host.
    pub(super) first: [PinnedScratch<'a, f64>; 3],
    pub(super) m1: DeviceScratch<'a, f64>,
    pub(super) q_t: DeviceScratch<'a, f64>,
    pub(super) lambda_o: DeviceScratch<'a, f64>,
    pub(super) lambda_c: DeviceScratch<'a, f64>,
    pub(super) zc: DeviceScratch<'a, f64>,
}

/// The tenants every width writes, the widest's.
pub(super) struct Loose<'a> {
    pub(super) sigma: Sigma<'a>,
    pub(super) walk: derivative::Tenants<'a>,
    /// The step's `stacks`, no Ḃ in them.
    pub(super) stacks: [DeviceScratch<'a, f64>; 6],
    pub(super) run: [DeviceScratch<'a, f64>; 3],
    pub(super) chunk: [DeviceScratch<'a, f64>; 4],
    pub(super) batch: [DeviceScratch<'a, f64>; 2],
    pub(super) h_bar: DeviceScratch<'a, f64>,
    pub(super) lambda: DeviceScratch<'a, f64>,
    pub(super) x_t: DeviceScratch<'a, f64>,
    pub(super) paired: DeviceScratch<'a, f64>,
    pub(super) readings: DeviceScratch<'a, f64>,
    pub(super) info: DeviceScratch<'a, i32>,
    pub(super) host_info: Option<PinnedScratch<'a, i32>>,
    pub(super) work: DeviceScratch<'a, f64>,
    pub(super) end: Option<PinnedScratch<'a, f64>>,
    pub(super) h_work: PinnedScratch<'a, f64>,
    pub(super) io: Option<PinnedScratch<'a, f64>>,
    pub(super) b_end: Option<PinnedScratch<'a, f64>>,
}

impl<'a> Fixed<'a> {
    /// The α strings and the β ones, α's again where they are the same.
    fn strings(&self) -> (&DeviceStringSet<'a>, &DeviceStringSet<'a>) {
        let (alpha, beta) = &self.strings;
        (alpha, beta.as_ref().unwrap_or(alpha))
    }

    /// The first derivatives' host ends.
    pub(super) fn host(&mut self) -> (&mut [f64], &mut [f64], &mut [f64], &mut [f64]) {
        let m1 = self.h_m1.as_mut().expect("M¹'s host end is home");
        let [s_x, h_x, v_x] = &mut self.first;
        (m1, s_x, h_x, v_x)
    }

    /// M¹, the CP columns and Q up.
    pub(super) fn up(
        &mut self,
        held: &mut Held<'_>,
        of: &Of<'_>,
        loose: &mut Loose<'a>,
        cp: &CasscfHessianResponseOutput,
    ) -> Status {
        let (cp_o, cp_c, _) = cp.lambda();
        let h_m1 = self.h_m1.take().expect("M¹'s host end is home");
        let len = h_m1.len();
        let _ = up(held, h_m1, len, &mut self.m1)?;
        for (host, into) in [
            (&cp_o[..of.x * of.count], &mut self.lambda_o),
            (&cp_c[..of.x * of.vectors.len()], &mut self.lambda_c),
            (of.rows.rows(), &mut self.q_t),
        ] {
            let b_end = loose.b_end.take().expect("home");
            loose.b_end = Some(copy_up(held, b_end, host, into)?);
        }
        Ok(())
    }
}

impl Of<'_> {
    /// The tenants of `t`, h and B over every orbital in theirs.
    pub(super) fn carve<'a>(
        &self,
        held: &mut Held<'_>,
        t: Tenants,
        scratch: &'a Lease<'_>,
    ) -> Result<(Fixed<'a>, Loose<'a>)> {
        let dev = |span| scratch.device(GPU0, span);
        let pin = |span| scratch.pinned(GPU0, span);
        let (dims, n) = (&self.shared.dims.eri, self.shared.dims.n_ao);
        let [mut hc, mut h_mo, mut b_mo] = t.point.map(dev);
        let b_end = integrals(
            self.manager,
            (dims, &self.shared.basis),
            held,
            (self.h, self.c, n),
            (&mut hc, &mut h_mo, &mut b_mo, pin(t.h_b)),
        )?;
        let [
            h_dot,
            whole,
            kappa,
            kappa_nr,
            c_dot,
            lambda_q,
            lambda_c,
            lambda_o,
        ] = t.stacks.map(dev);
        let [_, zc, h_bar, lambda, x_t] = t.multipliers.map(dev);
        let [_, paired] = t.pc_tenants.products;
        let [h_m1, s_x, h_x, v_x] = t.h_first.map(pin);
        let first = [s_x, h_x, v_x];
        let fixed = Fixed {
            strings: (t.strings).carve(held.gpu(GPU0).stream(), self.sets, scratch)?,
            h_mo,
            b_mo,
            h_m1: Some(h_m1),
            first,
            m1: dev(t.m1),
            q_t: dev(t.q_t),
            lambda_o,
            lambda_c,
            zc,
        };
        let loose = Loose {
            sigma: t.sigma.carve(scratch, GPU0),
            walk: t.walk.carve(scratch),
            stacks: [h_dot, whole, kappa, kappa_nr, c_dot, lambda_q],
            run: t.run.map(dev),
            chunk: t.chunk.map(dev),
            batch: t.batch.map(dev),
            h_bar,
            lambda,
            x_t,
            paired: dev(paired),
            readings: dev(t.pc_tenants.degenerate),
            info: scratch.device(GPU0, t.pc_tenants.info),
            host_info: Some(scratch.pinned(GPU0, t.pc_tenants.h_info)),
            work: dev(t.work),
            end: Some(pin(t.h_end)),
            h_work: pin(t.h_work),
            io: Some(pin(t.h_io)),
            b_end: Some(b_end),
        };
        Ok((fixed, loose))
    }

    /// The coordinates' stacks and the first batch's W at `width`, and the
    /// degenerate records.
    fn walked(
        &self,
        held: &mut Held<'_>,
        fixed: &Fixed<'_>,
        loose: &mut Loose<'_>,
        width: usize,
    ) -> Result<Found> {
        let (x, rd, q) = (self.x, self.vectors.len(), self.shared.dims.eri.n_aux);
        let cartesian = Cartesian {
            ao: (&fixed.first[0][..], &fixed.first[1][..]),
            m1: part(&fixed.m1, 0, 3 * q * q),
            c: self.c,
            lambda: (
                part(&fixed.lambda_o, 0, x * self.count),
                part(&fixed.lambda_c, 0, x * rd),
            ),
            theta: &[],
            w_dot: None,
        };
        let point = coordinates::At {
            manager: self.manager,
            shared: self.shared,
            aux: self.aux,
            pairs: self.pairs,
            f: self.f,
            pc: self.pc.is_some(),
            point_mo: (
                part(&fixed.h_mo, 0, self.m2),
                part(&fixed.b_mo, 0, self.qm2),
            ),
            strings: fixed.strings(),
            vector: self.vectors,
            qd: None,
        };
        let [h_run, b_run, k_run, c_run] = &mut loose.chunk;
        let (end, work) = (&mut loose.end, &mut loose.work);
        let to = Scratch::of(loose.run.each_mut(), [h_run, k_run, c_run], end, work);
        let [h_dot, whole, kappa, kappa_nr, c_dot, lambda_q] = &mut loose.stacks;
        let into = Stacks {
            q_t: part(&fixed.q_t, 0, self.rows.rows().len()),
            h_dot,
            fitted: Fitted::of(Some(width), [whole, b_run], loose.batch.each_mut()),
            kappa,
            kappa_nr,
            c_dot,
            lambda_q,
        };
        stacks(held, &mut loose.walk, &point, &cartesian, to, into)
    }

    /// The parts at `width` directions a batch ([`ProbeOutput::widths`]).
    pub(super) fn at_width(
        &self,
        held: &mut Held<'_>,
        fixed: &Fixed<'_>,
        loose: &mut Loose<'_>,
        pool: &HeldPool,
        width: usize,
    ) -> Result<[Vec<f64>; 5]> {
        let found = self.walked(held, fixed, loose, width)?;
        let (k, m2, q) = (self.rows.k(), self.m2, self.shared.dims.eri.n_aux);
        let [h_dot, _, kappa, kappa_nr, c_dot, _] = &loose.stacks;
        let h_dot = part(h_dot, 0, k * m2);
        let (c_dot, no_b) = (part(c_dot, 0, k * self.vectors.len()), part(&h_dot, 0, 0));
        let at = At {
            f: self.f,
            pc: self.pc,
            records: &found.degenerate,
            q: self.rows,
            keyed: self.keyed,
            x: self.x,
            point_mo: (part(&fixed.h_mo, 0, m2), part(&fixed.b_mo, 0, self.qm2)),
            strings: fixed.strings(),
            weights: &WEIGHTS,
            vectors: self.vectors,
            stacks: (h_dot, no_b, c_dot),
            rotating: (
                h_dot,
                no_b,
                part(kappa, 0, k * m2),
                part(kappa_nr, 0, k * m2),
            ),
        };
        let [slab, t] = &mut loose.batch;
        let mut on = Loop {
            width,
            source: WSource {
                manager: self.manager,
                dims: &self.shared.dims.eri,
                bases: (&self.shared.basis, self.aux),
                ao: (&fixed.first[0][..], &fixed.first[1][..]),
                m1: part(&fixed.m1, 0, 3 * q * q),
                c: self.c,
                coordinates: self.rows,
                q_t: part(&fixed.q_t, 0, self.rows.rows().len()),
            },
            t: part(&*t, 0, h_dot.len()),
            h_bar: part(&loose.h_bar, 0, m2),
            lambda: part(&loose.lambda, 0, self.qm2),
            slab,
            paired: &mut loose.paired,
            x_t: &mut loose.x_t,
            run: &mut loose.run,
            walk: &mut loose.walk,
            io: &mut loose.io,
            kept: None,
        };
        let tenants = DegenerateTenants {
            scratch: &mut loose.readings,
            info: &mut loose.info,
            host_info: &mut loose.host_info,
        };
        let run = Run {
            sigma: &mut loose.sigma,
            pool,
            end: &mut loose.end,
            h_work: &mut loose.h_work[..],
            work: &mut loose.work,
        };
        let z = part(&fixed.zc, 0, m2);
        let (hvp, last) = if self.pc.is_some() {
            let terms = pc_product(held, &at, z, &mut on, tenants, run)?;
            (terms.hvp, terms.degenerate)
        } else {
            let terms = sc_product(held, &at, z, &mut on, run)?;
            (terms.hvp, [terms.pairs as f64, terms.defect].to_vec())
        };
        let turn = Turn {
            point_mo: at.point_mo,
            stacks: at.rotating,
            h_bar: &mut loose.h_bar,
            lambda: &mut loose.lambda,
            x_t: &mut loose.x_t,
            io: &mut loose.io,
            b_end: &mut loose.b_end,
            end: &mut loose.end,
            work: &mut loose.work,
        };
        let r = turned(held, self.f, turn)?;
        Ok([hvp, r.tau, r.kappa, r.kappa_oo, last])
    }
}
