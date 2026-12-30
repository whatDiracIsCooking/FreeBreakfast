//! Holds [`response`](super::response)'s stages, methods of [`Line`] in
//! its order.
//!
//! [`Cut`] hands each stage its spans of the layout, and a stage carves
//! its tenants where it starts: [`Line::integrals`], [`Line::kept`] (z^c
//! and the kept tangents onto gpu0 and the parts' stacks started, between
//! the integrals and the product), [`Line::product`], [`Line::z_share`],
//! [`Line::solve`] and [`Line::parts`]. A later stage reads an earlier
//! one's tenants through what it returned ([`Integrals`], [`Kept`],
//! [`Shared`]); the pinned end the uploads go through passes each stage by
//! value, and [`Ends`] is what they all write through.

use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_mcscf::fock::Matrices;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::third_derivative::ThirdDerivative;
use fb_mcscf::zvector::BlockSpans;
use fb_mcscf::{derivative, third_derivative};

use super::calls::{At, PcEnds, hessian_product};
use super::cartesian::PartTenants;
use super::parts::{Inputs as PartInputs, parts};
use super::spans::PartSpans;
use super::{GPU0, Host, Inputs, Pc, Spans, WEIGHTS, accumulate, up};
use crate::nevpt2::cubic::one_root;
use crate::nevpt2::cubic_response::n_share::{NShare, n_share};
use crate::nevpt2::cubic_response::solve::{Responses, solve};
use crate::nevpt2::cubic_response::source::{Source, source};
use crate::nevpt2::cubic_response::z_share::{ZShare, z_share};
use crate::nevpt2::hessian_product::product_len;
use crate::nevpt2::hessian_tangents::Degenerate;
use crate::nevpt2::sc_hvp::EmptyReport;

/// The layout cut at the stages: the entry's own spans, then each
/// stage's.
pub(super) struct Cut {
    pub(super) width: usize,
    pub(super) h_io: Span<f64>,
    pub(super) h_end: Span<f64>,
    pub(super) work: Span<f64>,
    pub(super) pc: Option<Pc>,
    pub(super) info: Span<i32>,
    pub(super) h_info: Span<i32>,
    pub(super) integrals: IntegralSpans,
    pub(super) kept: KeptSpans,
    pub(super) products: Span<f64>,
    pub(super) share: ShareSpans,
    pub(super) block: BlockSpans,
    pub(super) body: one_root::Spans,
}

/// Stage 1's spans: the pinned M¹, S^x, h^x and V^x, M¹ and Qᵀ on gpu0,
/// the coordinates' stacks, a run's, and the walk's.
pub(super) struct IntegralSpans {
    h_first: [Span<f64>; 4],
    m1: Span<f64>,
    q_t: Span<f64>,
    integrals: [Span<f64>; 3],
    run: [Span<f64>; 3],
    walk: derivative::Spans,
}

/// The kept tangents' spans: the sigma, z^c, ḣ, Ḃ and ċ, and the parts'.
pub(super) struct KeptSpans {
    sigma: SigmaSpans,
    zc: Span<f64>,
    stacks: [Span<f64>; 3],
    parts: PartSpans,
}

/// Stage 3's spans: the packed multipliers and the operator's.
pub(super) struct ShareSpans {
    lambda: Span<f64>,
    op: third_derivative::Spans,
}

impl Cut {
    /// `spans` and the parts' body's layout `body`, a stage's spans
    /// together.
    pub(super) fn new(spans: Spans, body: one_root::Spans) -> Self {
        let Spans {
            width,
            sigma,
            m1,
            q_t,
            walk,
            run,
            integrals,
            stacks,
            zc,
            products,
            op,
            lambda,
            block,
            parts,
            work,
            pc,
            info,
            h_info,
            h_first,
            h_end,
            h_io,
            ..
        } = spans;
        Self {
            width,
            h_io,
            h_end,
            work,
            pc,
            info,
            h_info,
            integrals: IntegralSpans {
                h_first,
                m1,
                q_t,
                integrals,
                run,
                walk,
            },
            kept: KeptSpans {
                sigma,
                zc,
                stacks,
                parts,
            },
            products,
            share: ShareSpans { lambda, op },
            block,
            body,
        }
    }
}

/// The extents the stages share.
#[derive(Clone, Copy)]
pub(super) struct Extents {
    /// `n_ao`, which is `n_mo`, `n_aux` and `n_act`.
    n: usize,
    q: usize,
    m: usize,
    a: usize,
    /// `n_mo²` and `n_aux n_mo²`.
    m2: usize,
    qm2: usize,
    /// The Cartesians and the kept coordinates.
    pub(super) x: usize,
    k: usize,
    /// The determinants, the packed pairs and the two together.
    dim: usize,
    count: usize,
    per: usize,
    /// A direction's product's length.
    len: usize,
}

impl Extents {
    /// The extents of `i`'s run and its orbital pairs.
    ///
    /// # Errors
    /// [`Pairs::new`]'s.
    pub(super) fn new(i: &Inputs<'_>) -> Result<(Self, Pairs)> {
        let f = i.f;
        let (dims, n_atom) = i.at;
        let (n, q, a) = (dims.n_ao, dims.n_aux, f.counts.act);
        let m = n;
        let (m2, qm2, x) = (m * m, q * m * m, 3 * n_atom);
        let k = i.kept.1.len() / x;
        let dim = i.root.0.len();
        let pairs = Pairs::new(m, i.n_core, a)?;
        let count = pairs.count();
        let (per, len) = (count + dim, product_len(f, dim));
        let extents = Self {
            n,
            q,
            m,
            a,
            m2,
            qm2,
            x,
            k,
            dim,
            count,
            per,
            len,
        };
        Ok((extents, pairs))
    }
}

/// What every stage of [`response`](super::response) reads: the run's
/// inputs, the lease, the point, the pairs, PC's records and the extents.
pub(super) struct Line<'a, 'l, 'p> {
    pub(super) i: &'a Inputs<'a>,
    pub(super) scratch: &'l Lease<'p>,
    pub(super) strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    /// The core energy and the active-space integrals.
    pub(super) active: (f64, &'a ActiveSpaceInto<'a>),
    pub(super) h_mo: Part<'a, f64>,
    pub(super) b_mo: Part<'a, f64>,
    /// The Fock matrices, γ and Γ.
    pub(super) fock: &'a Matrices<'a>,
    pub(super) rdms: (Part<'a, f64>, Part<'a, f64>),
    /// H̃'s diagonal.
    pub(super) diagonal: &'a [f64],
    pub(super) pairs: Pairs,
    pub(super) records: Option<Vec<Degenerate>>,
    /// A run's coordinates at most, and the work's length.
    pub(super) width: usize,
    pub(super) work_len: usize,
    pub(super) e: Extents,
}

/// The ends every stage writes through: the GPUs, H̃, the pinned end, the
/// device work, PC's, the heap work and the host arrays.
pub(super) struct Ends<'e, 'h, 'l, 'o, 'q> {
    pub(super) held: &'e mut Held<'h>,
    pub(super) relaxed: &'e mut RelaxedHessian<'o, 'q>,
    pub(super) end: Option<PinnedScratch<'l, f64>>,
    pub(super) work: DeviceScratch<'l, f64>,
    pub(super) pc: Option<PcEnds<'e, 'l>>,
    pub(super) host_work: &'e mut [f64],
    pub(super) host: &'e mut Host,
}

/// What stage 1 leaves: S^x and h^x on the host, M¹ on gpu0, and the
/// coordinates' h^A, τ^A and W^A.
pub(super) struct Integrals<'l> {
    s_x: PinnedScratch<'l, f64>,
    h_x: PinnedScratch<'l, f64>,
    m1: DeviceScratch<'l, f64>,
    h_a: DeviceScratch<'l, f64>,
    tau_a: DeviceScratch<'l, f64>,
    w_a: DeviceScratch<'l, f64>,
}

/// The kept tangents on gpu0: the sigma, z^c, ḣ, Ḃ and ċ, and the parts'
/// tenants, their stacks started.
pub(super) struct Kept<'l> {
    sigma: Sigma<'l>,
    zc: DeviceScratch<'l, f64>,
    h: DeviceScratch<'l, f64>,
    b: DeviceScratch<'l, f64>,
    c: DeviceScratch<'l, f64>,
    pt: PartTenants<'l>,
}

/// What stage 3 leaves: Z's share, b^A, and the Lagrangian's (Z, z) at the
/// pinned end's head.
pub(super) struct Shared<'l> {
    share: ZShare,
    pub(super) b: Source,
    multipliers: PinnedScratch<'l, f64>,
}

/// The caller's b^A, z^c,A and (Z, z)^A, a coordinate after another.
pub(super) struct Out<'o> {
    pub(super) b: &'o mut [f64],
    pub(super) zc: &'o mut [f64],
    pub(super) z: &'o mut [f64],
}

/// What stage 4 leaves: the solve's responses, and the caller's z^c,A and
/// (Z, z)^A, written.
pub(super) struct Solved<'o> {
    pub(super) got: Responses,
    zc: &'o [f64],
    z: &'o [f64],
}

/// The tenants stage 1 and the kept tangents leave, which stage 5 takes.
pub(super) struct Carried<'l> {
    pub(super) integrals: Integrals<'l>,
    pub(super) kept: Kept<'l>,
}

impl<'l> Line<'_, 'l, '_> {
    /// Stage 1: the coordinates' (h^A, τ^A, W^A), an atom at a time taken
    /// into the coordinates at Q, `first` filling the host's first
    /// derivatives before the walk.
    pub(super) fn integrals(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        mut io: PinnedScratch<'l, f64>,
        spans: IntegralSpans,
        first: impl FnOnce([&mut [f64]; 4]),
    ) -> Result<(Integrals<'l>, PinnedScratch<'l, f64>)> {
        let _stage = scope!(info, "integrals");
        let (i, scratch) = (self.i, self.scratch);
        let Extents {
            n,
            q,
            m2,
            qm2,
            x,
            k,
            ..
        } = self.e;
        let ((dims, n_atom), manager) = (i.at, i.manager);
        let (rows, c) = (i.kept.1, i.build.0);
        let held = &mut *ends.held;
        let dev = |span| scratch.device(GPU0, span);
        let [mut h_m1, mut s_x, mut h_x, mut v_x] = spans.h_first.map(|s| scratch.pinned(GPU0, s));
        first([&mut h_m1[..], &mut s_x[..], &mut h_x[..], &mut v_x[..]]);
        let mut m1 = dev(spans.m1);
        let _ = turn_read!(held.gpu(GPU0).stream().upload(&mut m1, h_m1)?)?;
        let mut q_t = dev(spans.q_t);
        io = up(held, io, rows, &mut q_t)?;
        let q_t = part(&q_t, 0, x * k);
        let [mut h_a, mut tau_a, mut w_a] = spans.integrals.map(dev);
        let [mut h_run, mut tau_run, mut w_run] = spans.run.map(dev);
        for (stack, l) in [(&mut h_a, m2), (&mut tau_a, m2), (&mut w_a, qm2)] {
            held.gpu(GPU0)
                .stream()
                .zero(&mut part_mut(stack, 0, k * l))?;
        }
        let mut walk = spans.walk.carve(scratch);
        for atom in 0..n_atom {
            let block = 3 * atom * n * n..3 * (atom + 1) * n * n;
            walk.integrals(
                manager,
                (dims, i.bases),
                held,
                atom..atom + 1,
                (&s_x[block.clone()], &h_x[block]),
                part(&m1, 0, 3 * q * q),
                c,
                (&mut h_run, &mut tau_run, &mut w_run),
            )?;
            let gpu = held.gpu(GPU0);
            for (chunk, rows, stack) in [
                (&h_run, m2, &mut h_a),
                (&tau_run, m2, &mut tau_a),
                (&w_run, qm2, &mut w_a),
            ] {
                let into = &mut part_mut(stack, 0, k * rows);
                accumulate(
                    gpu,
                    (q_t, x),
                    (3 * atom, 3),
                    (part(chunk, 0, 3 * rows), rows),
                    into,
                )?;
            }
        }
        let integrals = Integrals {
            s_x,
            h_x,
            m1,
            h_a,
            tau_a,
            w_a,
        };
        Ok((integrals, io))
    }

    /// The sigma, the Lagrangian's z^c and the kept ḣ, Ḃ and ċ up onto
    /// gpu0, and the parts' stacks started from them.
    pub(super) fn kept(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        mut io: PinnedScratch<'l, f64>,
        spans: KeptSpans,
    ) -> Result<(Kept<'l>, PinnedScratch<'l, f64>)> {
        let (i, scratch) = (self.i, self.scratch);
        let Extents {
            m2, qm2, k, dim, ..
        } = self.e;
        let ([h_dot, b_dot, c_dot, _, _], rows, _) = i.kept;
        let (held, host) = (&mut *ends.held, &mut *ends.host);
        let dev = |span| scratch.device(GPU0, span);
        let sigma = spans.sigma.carve(scratch, GPU0);
        let mut zc = dev(spans.zc);
        io = up(held, io, &i.lagrangian.0[..m2], &mut zc)?;
        let [mut h_dev, mut b_dev, mut c_dev] = spans.stacks.map(dev);
        for (host, into) in [
            (h_dot, &mut h_dev),
            (b_dot, &mut b_dev),
            (c_dot, &mut c_dev),
        ] {
            io = up(held, io, host, into)?;
        }
        let mut pt = spans.parts.carve(scratch);
        let directions =
            [(&h_dev, m2), (&b_dev, qm2), (&c_dev, dim)].map(|(d, l)| part(d, 0, k * l));
        io = pt.start(held, (rows, host), io, (directions, [m2, qm2, dim]))?;
        let kept = Kept {
            sigma,
            zc,
            h: h_dev,
            b: b_dev,
            c: c_dev,
            pt,
        };
        Ok((kept, io))
    }

    /// Stage 2: the Hessian's first-order product along the kept t_A at
    /// z^c, a run of coordinates at a time, each run's 𝔞^C and N share,
    /// then the reports handed to `refuse`.
    pub(super) fn product(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        kept: &mut Kept<'l>,
        products: Span<f64>,
        refuse: impl FnOnce(&[EmptyReport]) -> Status,
    ) -> Result<NShare> {
        let _stage = scope!(info, "product");
        let (i, f, width, work_len) = (self.i, self.i.f, self.width, self.work_len);
        let Extents {
            m2,
            qm2,
            k,
            dim,
            len,
            ..
        } = self.e;
        let Ends {
            held,
            end,
            work,
            pc,
            host_work,
            ..
        } = ends;
        let (sigma, pt) = (&mut kept.sigma, &mut kept.pt);
        let (h_dev, b_dev, c_dev) = (&kept.h, &kept.b, &kept.c);
        let point_mo = (self.h_mo, self.b_mo);
        let at = At::new(f, point_mo, i.root.0, part(&kept.zc, 0, m2), self.strings);
        let mut products = self.scratch.device(GPU0, products);
        let mut reports = Vec::new();
        let mut n: Option<NShare> = None;
        for start in (0..k).step_by(width) {
            let w = width.min(k - start);
            let directions = (
                part(h_dev, start * m2, w * m2),
                part(b_dev, start * qm2, w * qm2),
                part(c_dev, start * dim, w * dim),
            );
            let got = hessian_product(
                held.gpu(GPU0),
                at,
                &mut *sigma,
                directions,
                &mut part_mut(&mut products, 0, w * len),
                (&mut *end, &mut **host_work),
                (&mut part_mut(work, 0, work_len), pc.as_mut()),
            )?;
            reports.extend(got);
            let run = part(&products, 0, w * len);
            pt.first_order(held.gpu(GPU0), (start, w), (run, [m2, qm2, dim]))?;
            let share = n_share(
                held.gpu(GPU0),
                f,
                part(&products, 0, w * len),
                dim,
                &mut *end,
            )?;
            match n.as_mut() {
                Some(n) => {
                    n.rows.extend(share.rows);
                    n.koo.extend(share.koo);
                }
                None => n = Some(share),
            }
        }
        let n = n.ok_or_else(|| Error::config(format!("{}: no coordinates", i.name)))?;
        refuse(&reports)?;
        Ok(n)
    }

    /// Stage 3: Z's share at the Lagrangian's (Z, z), the operator along
    /// it, and b^A from it and the product's N share `n`.
    pub(super) fn z_share(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        io: PinnedScratch<'l, f64>,
        kept: &mut Kept<'l>,
        integrals: &Integrals<'l>,
        spans: ShareSpans,
        n: NShare,
    ) -> Result<Shared<'l>> {
        let _stage = scope!(info, "z share");
        let (i, scratch, strings, work_len) = (self.i, self.scratch, self.strings, self.work_len);
        let Extents {
            m,
            a,
            m2,
            qm2,
            k,
            dim,
            count,
            per,
            ..
        } = self.e;
        let ((dims, _), manager) = (i.at, i.manager);
        let ([_, _, c_dot, kappa, _], _, _) = i.kept;
        let (vector, (c, h)) = (i.root.0, i.build);
        let Ends {
            held,
            relaxed,
            end,
            work,
            ..
        } = ends;
        let (z_o, z_c) = i.lagrangian.1;
        let mut lambda = scratch.device(GPU0, spans.lambda);
        let stream = held.gpu(GPU0).stream();
        stream.copy_device(&mut part_mut(&mut lambda, 0, count), &part(&z_o, 0, count))?;
        stream.copy_device(&mut part_mut(&mut lambda, count, dim), &part(&z_c, 0, dim))?;
        let multipliers = turn_read!(stream.download(io, &part(&lambda, 0, per))?)?;
        let mut op = spans.op.carve(scratch);
        let mut third = ThirdDerivative::new(
            manager,
            (dims, i.bases.0),
            held,
            (c, h),
            strings,
            (vector, &WEIGHTS),
            part(&lambda, 0, per),
            &mut op,
        )?;
        let share = z_share(
            held,
            (&mut third, &mut **relaxed),
            (&mut kept.sigma, strings),
            (m, i.n_core, a),
            (vector, (&multipliers[..count], &multipliers[count..per])),
            (
                &part(&integrals.h_a, 0, k * m2),
                &part(&integrals.tau_a, 0, k * m2),
                &part(&integrals.w_a, 0, k * qm2),
            ),
            (kappa, c_dot),
            &mut part_mut(work, 0, work_len),
            &mut *end,
        )?;
        let b = source(n, &share);
        Ok(Shared {
            share,
            b,
            multipliers,
        })
    }

    /// Stage 4: z^c,A and (Z, z)^A, under PC past the degenerate-pair
    /// records, written with `b` = b^A into `out`.
    pub(super) fn solve<'o>(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        kept: &mut Kept<'l>,
        block: BlockSpans,
        b: &Source,
        out: Out<'o>,
    ) -> Result<Solved<'o>> {
        let _stage = scope!(info, "solve");
        let (i, f, strings, work_len) = (self.i, self.i.f, self.strings, self.work_len);
        let Extents {
            m2,
            k,
            dim,
            count,
            per,
            ..
        } = self.e;
        let (vector, eps, tolerance) = i.root;
        let Ends {
            held,
            relaxed,
            end,
            work,
            host_work,
            ..
        } = ends;
        let mut block = block.carve(self.scratch);
        let got = solve(
            held,
            (&mut block, &mut **relaxed),
            (self.diagonal, tolerance),
            f,
            (b, eps, self.records.as_deref()),
            ((self.h_mo, self.b_mo), vector),
            (&mut kept.sigma, strings),
            (&mut *end, &mut **host_work),
            &mut part_mut(work, 0, work_len),
        )?;
        let Out {
            b: b_out,
            zc: zc_out,
            z: z_out,
        } = out;
        for c in 0..k {
            let column = &mut b_out[c * (per + m2)..(c + 1) * (per + m2)];
            column[..per].copy_from_slice(&b.rows[c * per..(c + 1) * per]);
            column[per..].copy_from_slice(&b.koo[c * m2..(c + 1) * m2]);
            let z = &mut z_out[c * per..(c + 1) * per];
            z[..count].copy_from_slice(&got.orbital[c * count..(c + 1) * count]);
            z[count..].copy_from_slice(&got.ci[c * dim..(c + 1) * dim]);
        }
        zc_out.copy_from_slice(&got.zc[..k * m2]);
        Ok(Solved {
            got,
            zc: zc_out,
            z: z_out,
        })
    }

    /// Stage 5: the eight parts by [`parts`] onto `into`; returns the
    /// product's raw asymmetry and ‖(Z, z)‖.
    pub(super) fn parts(
        &self,
        ends: Ends<'_, '_, 'l, '_, '_>,
        carried: Carried<'l>,
        shared: Shared<'l>,
        solved: &Solved<'_>,
        body: one_root::Spans,
        into: [&mut [f64]; 8],
    ) -> Result<(f64, f64)> {
        let i = self.i;
        let Extents {
            q,
            m2,
            x,
            dim,
            count,
            ..
        } = self.e;
        let ([_, _, _, kappa, kappa_nr], rows, _) = i.kept;
        let vector = i.root.0;
        let Ends {
            held,
            relaxed,
            mut end,
            mut work,
            mut pc,
            host_work,
            host,
        } = ends;
        let Carried { integrals, kept } = carried;
        let Kept {
            mut sigma,
            zc,
            mut pt,
            ..
        } = kept;
        let inputs = PartInputs {
            f: i.f,
            manager: i.manager,
            at: i.at,
            bases: i.bases,
            charges: i.charges,
            build: i.build,
            fit: (i.metric, part(&integrals.m1, 0, 3 * q * q)),
            ao: (&integrals.s_x[..], &integrals.h_x[..]),
            point: (self.h_mo, self.b_mo, vector),
            zc: part(&zc, 0, m2),
            strings: self.strings,
            active: self.active,
            fock: self.fock,
            rdms: self.rdms,
            rows,
            kappa: (kappa, kappa_nr),
            share: &shared.share,
            x_n: i.lagrangian.2,
            cp: (&i.cp.0[..x * count], &i.cp.1[..x * dim]),
            pairs: &self.pairs,
        };
        parts(
            &inputs,
            held,
            (&mut pt, body, self.scratch),
            (relaxed, &mut sigma),
            (&mut end, shared.multipliers, &mut work),
            ((solved.zc, solved.z), into, (host, host_work)),
            pc.as_mut(),
        )
    }
}
