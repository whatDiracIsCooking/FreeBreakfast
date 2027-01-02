//! `nevpt2_hessian_response`'s second stage, the tangents
//! ([`Body::tangents`]): the CP columns and Q up, the coordinates' stacks
//! a run of atoms at a time, the kept tangents and SC's mixing refusal,
//! kept in a [`Tangents`] for the stages after.

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_mcscf::derivative;
use fb_mrpt::nevpt2::hessian::Coordinates;
use fb_mrpt::nevpt2::hessian_tangents::Degenerate;

use super::super::batches::batched;
use super::super::coordinates::{
    At, Cartesian, Fitted, Found, Scratch, Stacks, coordinates, stacks,
};
use super::super::dynamic::Weights;
use super::super::tenants::{copy_up, down, keep};
use super::super::terms::mix;
use super::point::{Fixed, Point};
use super::{Body, Reads};
use crate::steps::GPU0;

/// The tangents' spans of the step's layout.
pub(super) struct Spans {
    /// Every coordinate's ḣ, Ḃ, κ, κ_nr and ċ, then λ_o in the
    /// coordinates, then the Cartesian CP columns λ_c and λ_o.
    pub(super) stacks: [Span<f64>; 8],
    pub(super) q_t: Span<f64>,
    /// A run's h^x, τ^x and W^x.
    pub(super) run: [Span<f64>; 3],
    /// A run's Cartesian ḣ, Ḃ, κ and ċ.
    pub(super) chunk: [Span<f64>; 4],
    /// A batch's slab and every coordinate's T, where the product goes by
    /// batches.
    pub(super) batch: [Span<f64>; 2],
    pub(super) walk: derivative::Spans,
    pub(super) work: Span<f64>,
    pub(super) h_end: Span<f64>,
    pub(super) h_kappa: Span<f64>,
}

/// What of the tangents no later stage writes: the coordinates and their
/// stacks on gpu0.
pub(super) struct Kept<'a> {
    pub(super) h_dot: DeviceScratch<'a, f64>,
    /// Empty where the product goes by batches.
    pub(super) b_dot: DeviceScratch<'a, f64>,
    pub(super) kappa: DeviceScratch<'a, f64>,
    pub(super) kappa_nr: DeviceScratch<'a, f64>,
    pub(super) c_dot: DeviceScratch<'a, f64>,
    /// Q.
    pub(super) q: Coordinates,
    /// Whether `[hessian] coordinates` gave Q.
    pub(super) keyed: bool,
    /// PC's degenerate records along the Cartesians, until the `Output`
    /// keeps them.
    pub(super) records: Vec<Degenerate>,
}

/// What the walk leaves the product's batches
/// ([`Loop`](super::super::batches::Loop)), its tenants among them.
pub(super) struct Walked<'a> {
    /// The directions a batch takes.
    pub(super) width: usize,
    /// The first batch's W at its head.
    pub(super) slab: DeviceScratch<'a, f64>,
    /// Every coordinate's T.
    pub(super) t: DeviceScratch<'a, f64>,
    /// Q's rows on gpu0.
    pub(super) q_t: DeviceScratch<'a, f64>,
    /// A run's h^x, τ^x and W^x.
    pub(super) run: [DeviceScratch<'a, f64>; 3],
}

/// The tangents' tenants and findings, the stage's result.
pub(super) struct Tangents<'a> {
    pub(super) kept: Kept<'a>,
    /// None where Ḃ is a stack.
    pub(super) walked: Option<Walked<'a>>,
    /// The derivative's walk.
    pub(super) walk: derivative::Tenants<'a>,
    /// The tangents', the product's and the rotation terms' device
    /// scratch.
    pub(super) work: DeviceScratch<'a, f64>,
    /// The three calls' host end, home between two.
    pub(super) end: Option<PinnedScratch<'a, f64>>,
    pub(super) found: Found,
    /// SC's mixing step, infinite under PC.
    pub(super) mix: f64,
    /// A QD state's weight terms at dynamic weights.
    pub(super) dynamic: Option<Weights>,
    /// The CP columns of the Cartesians, λ_o.
    pub(super) cp_o: &'a [f64],
    /// The CP columns of the Cartesians, λ_c.
    pub(super) cp_c: &'a [f64],
}

impl Reads<'_> {
    /// What the tangents are taken at: the reads and the `point`.
    fn tangents_at<'s>(&'s self, point: &'s Fixed<'_>) -> At<'s> {
        At {
            manager: self.manager,
            shared: self.shared,
            aux: self.aux,
            pairs: self.pairs,
            f: self.f,
            pc: self.pc.is_some(),
            point_mo: point.point_mo(self.lens.m2, self.lens.qm2),
            strings: point.strings(),
            vector: self.vector,
            qd: (self.quasi).then_some((self.weights, self.casscf.energies())),
        }
    }
}

impl<'a> Body<'_, 'a> {
    /// SC's mixing step ([`mix`]) over the `k` coordinates' κ and κ_nr,
    /// read into the copies' end and `h_kappa`.
    ///
    /// # Errors
    /// A read's failure and [`mix`]'s refusal.
    ///
    /// # Panics
    /// If the copies' host end is not home: an earlier copy failed and
    /// took it.
    fn mixing(
        &mut self,
        held: &mut Held<'_>,
        h_kappa: PinnedScratch<'a, f64>,
        kappa: &DeviceScratch<'a, f64>,
        kappa_nr: &DeviceScratch<'a, f64>,
        k: usize,
    ) -> Result<f64> {
        let (r, len) = (self.r, k * self.r.lens.m2);
        let h_kappa = down(held, h_kappa, kappa_nr, len)?;
        let home = self.io.take().expect("the copies' host end is home");
        let h_total = down(held, home, kappa, len)?;
        let (eps, lens) = (r.casscf.orbital_energies(), r.lens);
        let (total, nonredundant) = (&h_total[..len], &h_kappa[..len]);
        let mix = mix(r.pc.is_some(), total, nonredundant, eps, lens.nc, lens.a)?;
        self.io = Some(h_total);
        Ok(mix)
    }

    /// The tangents at `point`: the coordinates' stacks, kept where the
    /// `Output` keeps them, and SC's mixing step.
    ///
    /// # Errors
    /// [`coordinates`]', [`Weights::of`]'s, a copy's, [`stacks`]' and
    /// [`mix`]'s refusal.
    ///
    /// # Panics
    /// If the copies' host end is not home: an earlier copy failed and
    /// took it.
    pub(super) fn tangents(
        &mut self,
        held: &mut Held<'_>,
        point: &Point<'a>,
        spans: Spans,
    ) -> Result<Tangents<'a>> {
        let r = self.r;
        let (shared, scratch) = (r.shared, r.scratch);
        let (x, count, rd) = (r.lens.x, r.lens.count, r.lens.rd);
        let dev = |span| scratch.device(GPU0, span);

        let stage = scope!(info, "tangents");
        let [
            mut h_dot,
            mut b_dot,
            mut kappa,
            mut kappa_nr,
            mut c_dot,
            mut lambda_q,
            mut lambda_c,
            mut lambda_o,
        ] = spans.stacks.map(dev);
        // The CP columns of the Cartesians, the field's three past them.
        let (cp_o, cp_c, cp_t) = r.cp.lambda();
        let rotating = cp_t.len() / (cp_o.len() / count.max(1)).max(1);
        let (cp_o, cp_c, cp_t) = (&cp_o[..x * count], &cp_c[..x * rd], &cp_t[..x * rotating]);
        let (q_rows, keyed) = coordinates(shared)?;
        let k = q_rows.k();
        let dynamic = Weights::of(r.view, r.quasi, x)?;
        let mut q_t = dev(spans.q_t);
        for (host, into) in [
            (cp_o, &mut lambda_o),
            (cp_c, &mut lambda_c),
            (q_rows.rows(), &mut q_t),
        ] {
            let end = self.io.take().expect("the copies' host end is home");
            self.io = Some(copy_up(held, end, host, into)?);
        }
        let mut run = spans.run.map(dev);
        let [mut h_run, mut b_run, mut k_run, mut c_run] = spans.chunk.map(dev);
        let [mut slab, mut t] = spans.batch.map(dev);
        let width = batched(r.pc, r.quasi).then(|| self.out.directions.min(k));
        let mut walk = spans.walk.carve(scratch);
        let mut work = dev(spans.work);
        let mut end = Some(scratch.pinned(GPU0, spans.h_end));
        let cartesian = Cartesian {
            ao: (&point.fixed.s_x[..], &point.fixed.h_x[..]),
            m1: point.fixed.m1(r.lens.q),
            c: r.c,
            lambda: (part(&lambda_o, 0, x * count), part(&lambda_c, 0, x * rd)),
            theta: cp_t,
            w_dot: dynamic.as_ref().map(|d| &d.w_dot[..]),
        };
        let at = r.tangents_at(&point.fixed);
        let chunk = [&mut h_run, &mut k_run, &mut c_run];
        let tangent_scratch = Scratch::of(run.each_mut(), chunk, &mut end, &mut work);
        let whole = [&mut b_dot, &mut b_run];
        let fitted = Fitted::of(width, whole, [&mut slab, &mut t]);
        let to_stacks = Stacks {
            q_t: part(&q_t, 0, x * k),
            h_dot: &mut h_dot,
            fitted,
            kappa: &mut kappa,
            kappa_nr: &mut kappa_nr,
            c_dot: &mut c_dot,
            lambda_q: &mut lambda_q,
        };
        let mut found = stacks(held, &mut walk, &at, &cartesian, tangent_scratch, to_stacks)?;
        let records = std::mem::take(&mut found.degenerate);
        let stacks = [&h_dot, &b_dot, &c_dot, &kappa, &kappa_nr];
        keep(held, &mut self.io, stacks, self.out, q_rows.rows())?;
        let mix = self.mixing(
            held,
            scratch.pinned(GPU0, spans.h_kappa),
            &kappa,
            &kappa_nr,
            k,
        )?;
        drop(stage);
        Ok(Tangents {
            kept: Kept {
                h_dot,
                b_dot,
                kappa,
                kappa_nr,
                c_dot,
                q: q_rows,
                keyed,
                records,
            },
            walked: width.map(|width| Walked {
                width,
                slab,
                t,
                q_t,
                run,
            }),
            walk,
            work,
            end,
            found,
            mix,
            dynamic,
            cp_o,
            cp_c,
        })
    }
}
