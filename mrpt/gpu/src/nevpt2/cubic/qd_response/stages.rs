//! Holds [`qd_response`](super::qd_response())'s six stages, methods of
//! [`Line`] in its order.
//!
//! [`Cut`] hands each stage its spans of the layout, and a stage carves
//! its tenants where it starts: [`Line::integrals`], [`Line::adjoint`],
//! [`Line::kept`] (the kept tangents onto gpu0 and the Cartesians' stacks,
//! between the adjoint and the product) and [`Line::product`] here,
//! [`Line::shares`], [`Line::solve`] and [`Line::parts`] in `solve`. A later stage
//! reads an earlier one's tenants through what it returned
//! ([`Integrals`], [`Adjoint`], [`KeptStacks`]); the pinned end the
//! uploads go through passes each stage by value, and [`Ends`] is what
//! they all write through.

use fb_ci::rdm::Parity;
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
use fb_mcscf::zvector::BlockSpans;
use fb_mcscf::{derivative, third_derivative};

use super::calls::{At, qd_hessian_product, walk as walk_back};
use super::dynamic::Kept;
use super::spans::RootSpans;
use super::{Dynamic, GPU0, Host, Inputs, PcEnds, Spans, accumulate, up};
use crate::nevpt2::cubic::qd_body;
use crate::nevpt2::cubic::response::Pc;
use crate::nevpt2::cubic_response::qd_n_share::{QdNShare, qd_n_share};
use crate::nevpt2::cubic_response::qd_solve::QdResponses;
use crate::nevpt2::cubic_response::source::Source;
use crate::nevpt2::hessian_product::product_len;
use crate::nevpt2::hessian_tangents::Degenerate;
use crate::nevpt2::pc_adjoint::HeldPool;
use crate::nevpt2::qd_adjoint::qd_adjoint;
use crate::nevpt2::qd_hvp::QdEmptyReport;
use crate::nevpt2::zc;

mod solve;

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
    pub(super) adjoint: AdjointSpans,
    pub(super) kept: KeptSpans,
    pub(super) products: Span<f64>,
    pub(super) shares: ShareSpans,
    pub(super) block: BlockSpans,
    pub(super) body: BodySpans,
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

/// Stage 2's spans: the sigma, z^c, N's adjoint and the walk's arrays.
pub(super) struct AdjointSpans {
    sigma: SigmaSpans,
    zc: Span<f64>,
    adjoint: [Span<f64>; 4],
    arrays: [Span<f64>; 2],
}

/// The kept tangents' spans: ḣ, Ḃ and ċ, Q, the Cartesians' stacks and
/// 𝔞^C's.
pub(super) struct KeptSpans {
    kept: [Span<f64>; 3],
    q: Span<f64>,
    stacks: [Span<f64>; 6],
    first: [Span<f64>; 3],
}

/// Stage 4's spans: the packed multipliers and the operator's.
pub(super) struct ShareSpans {
    lambda: Span<f64>,
    op: third_derivative::Spans,
}

/// Stage 6's spans: each root's, a line's and its pinned ends, and the
/// body's layout.
pub(super) struct BodySpans {
    roots: Vec<RootSpans>,
    line: Span<f64>,
    h_line: Span<f64>,
    h_chunk: Span<f64>,
    body: qd_body::Spans,
}

impl Cut {
    /// `spans` and the body's layout `body`, a stage's spans together.
    pub(super) fn new(spans: Spans, body: qd_body::Spans) -> Self {
        let Spans {
            width,
            sigma,
            m1,
            q_t,
            q,
            walk,
            run,
            integrals,
            kept,
            zc,
            products,
            op,
            lambda,
            block,
            stacks,
            first,
            adjoint,
            arrays,
            roots,
            line,
            h_line,
            h_chunk,
            work,
            h_first,
            h_end,
            h_io,
            pc,
            info,
            h_info,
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
            adjoint: AdjointSpans {
                sigma,
                zc,
                adjoint,
                arrays,
            },
            kept: KeptSpans {
                kept,
                q,
                stacks,
                first,
            },
            products,
            shares: ShareSpans { lambda, op },
            block,
            body: BodySpans {
                roots,
                line,
                h_line,
                h_chunk,
                body,
            },
        }
    }
}

/// The extents the stages share.
#[derive(Clone, Copy)]
pub(super) struct Extents {
    /// `n_ao` and `n_aux`.
    n: usize,
    q: usize,
    /// `n_mo`, `n_core` and `n_act`.
    m: usize,
    nc: usize,
    a: usize,
    /// `n_mo²` and `n_aux n_mo²`.
    m2: usize,
    qm2: usize,
    /// The Cartesians and the kept coordinates.
    x: usize,
    k: usize,
    /// The roots, every root's determinants and one's.
    r: usize,
    ny: usize,
    dim: usize,
    /// The packed pairs; with every root's CI rows; with every pair of
    /// roots too.
    count: usize,
    cas: usize,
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
        let (n, q, a, nc) = (dims.n_ao, dims.n_aux, f.counts.act, f.counts.core);
        let m = f.n_mo();
        let (m2, qm2, x) = (m * m, q * m * m, 3 * n_atom);
        let k = i.kept.1.len() / x;
        let (weights, _, vectors) = i.average;
        let (r, ny) = (weights.len(), vectors.len());
        let dim = ny / r;
        let pairs = Pairs::new(m, nc, a)?;
        let (count, n_pairs) = (pairs.count(), r * (r - 1) / 2);
        let (cas, per, len) = (count + ny, count + ny + n_pairs, product_len(f, ny));
        let extents = Self {
            n,
            q,
            m,
            nc,
            a,
            m2,
            qm2,
            x,
            k,
            r,
            ny,
            dim,
            count,
            cas,
            per,
            len,
        };
        Ok((extents, pairs))
    }
}

/// What every stage of [`qd_response`](super::qd_response()) reads: the
/// run's inputs, the lease, the point, the pool, the dynamic weights'
/// kept derivatives, PC's records and the extents.
pub(super) struct Line<'a, 'l, 'p> {
    pub(super) i: &'a Inputs<'a>,
    pub(super) scratch: &'l Lease<'p>,
    pub(super) strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    /// The core energy and the active-space integrals.
    pub(super) active: (f64, &'a ActiveSpaceInto<'a>),
    pub(super) h_mo: Part<'a, f64>,
    pub(super) b_mo: Part<'a, f64>,
    /// The average's Fock matrices, γ and Γ.
    pub(super) fock: &'a Matrices<'a>,
    pub(super) rdms: (Part<'a, f64>, Part<'a, f64>),
    /// H̃'s diagonal.
    pub(super) diagonal: &'a [f64],
    pub(super) pairs: Pairs,
    pub(super) pool: &'a HeldPool,
    pub(super) moving: Option<(&'a Dynamic<'a>, Kept)>,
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

/// What stage 1 leaves: S^x and h^x on the host, M¹ and Qᵀ on gpu0, and
/// the coordinates' h^A, τ^A and W^A.
pub(super) struct Integrals<'l> {
    s_x: PinnedScratch<'l, f64>,
    h_x: PinnedScratch<'l, f64>,
    m1: DeviceScratch<'l, f64>,
    h_a: DeviceScratch<'l, f64>,
    tau_a: DeviceScratch<'l, f64>,
    w_a: DeviceScratch<'l, f64>,
}

/// What stage 2 leaves: the sigma, z^c on gpu0 and N's adjoint (h̄, Λ, y,
/// 𝒲).
pub(super) struct Adjoint<'l> {
    sigma: Sigma<'l>,
    zc: DeviceScratch<'l, f64>,
    adjoint: [DeviceScratch<'l, f64>; 4],
}

/// The kept tangents on gpu0: ḣ, Ḃ and ċ, Q column-major, the Cartesians'
/// stacks and 𝔞^C's.
pub(super) struct KeptStacks<'l> {
    h: DeviceScratch<'l, f64>,
    b: DeviceScratch<'l, f64>,
    c: DeviceScratch<'l, f64>,
    to_cartesian: DeviceScratch<'l, f64>,
    stacks: [DeviceScratch<'l, f64>; 6],
    first: [DeviceScratch<'l, f64>; 3],
}

/// The tenants stages 1 and 2 and the kept tangents leave, which stage 6
/// takes.
pub(super) struct Carried<'l> {
    pub(super) integrals: Integrals<'l>,
    pub(super) adjoint: Adjoint<'l>,
    pub(super) kept: KeptStacks<'l>,
}

/// What stage 3 leaves: N's share and the product's ṗ.
pub(super) struct Product {
    n_share: QdNShare,
    omega: Vec<f64>,
}

/// What stage 4 leaves: b^A and the product's ṗ, at dynamic weights with
/// the shares' own.
pub(super) struct Sourced {
    b: Source,
    omega: Vec<f64>,
}

/// The caller's b^A, z^c,A and (Z, {z_r}, Θ)^A, which stage 5 writes.
pub(super) struct Out<'o> {
    pub(super) b: &'o mut [f64],
    pub(super) zc: &'o mut [f64],
    pub(super) z: &'o mut [f64],
}

/// What stage 5 leaves: the solve's responses, μ^A, the equal pairs' θ^A,
/// and the caller's z^c,A and (Z, {z_r}, Θ)^A as written.
pub(super) struct Solved<'o> {
    pub(super) got: QdResponses,
    pub(super) mu: Vec<f64>,
    turned: Vec<f64>,
    zc: &'o [f64],
    z: &'o [f64],
}

impl<'l> Line<'_, 'l, '_> {
    /// Stage 1: the coordinates' (h^A, τ^A, W^A), an atom at a time, taken
    /// into the coordinates at Q, `first` filling the host's M¹, S^x, h^x
    /// and V^x before the walk.
    pub(super) fn integrals(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        mut io: PinnedScratch<'l, f64>,
        spans: IntegralSpans,
        first: impl FnOnce([&mut [f64]; 4]),
    ) -> Result<(Integrals<'l>, PinnedScratch<'l, f64>)> {
        let _stage = scope!(info, "integrals");
        let (i, scratch, held) = (self.i, self.scratch, &mut *ends.held);
        let Extents {
            n,
            q,
            m2,
            qm2,
            x,
            k,
            ..
        } = self.e;
        let ((dims, n_atom), manager, rows) = (i.at, i.manager, i.kept.1);
        let c = i.build.0;
        let dev = |span| scratch.device(GPU0, span);
        let [mut h_m1, mut s_x, mut h_x, mut v_x] = spans.h_first.map(|s| scratch.pinned(GPU0, s));
        first([&mut h_m1[..], &mut s_x[..], &mut h_x[..], &mut v_x[..]]);
        let mut m1 = dev(spans.m1);
        let _ = turn_read!(held.gpu(GPU0).stream().upload(&mut m1, h_m1)?)?;
        let mut q_t = dev(spans.q_t);
        io = up(held, io, rows, &mut q_t)?;
        let q_at = part(&q_t, 0, x * k);
        let [mut h_a, mut tau_a, mut w_a] = spans.integrals.map(dev);
        let [mut h_run, mut tau_run, mut w_run] = spans.run.map(dev);
        for (stack, l) in [(&mut h_a, m2), (&mut tau_a, m2), (&mut w_a, qm2)] {
            (held.gpu(GPU0).stream()).zero(&mut part_mut(stack, 0, k * l))?;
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
            for (chunk, l, stack) in [
                (&h_run, m2, &mut h_a),
                (&tau_run, m2, &mut tau_a),
                (&w_run, qm2, &mut w_a),
            ] {
                accumulate(
                    held.gpu(GPU0),
                    (q_at, x),
                    (3 * atom, 3),
                    (part(chunk, 0, 3 * l), l),
                    &mut part_mut(stack, 0, k * l),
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

    /// Stage 2: N's adjoint at the point, E^corr\[W\]'s by [`qd_adjoint`],
    /// then Φ^SA's at z^c onto it, the point and y read to the host.
    pub(super) fn adjoint(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        mut io: PinnedScratch<'l, f64>,
        spans: AdjointSpans,
    ) -> Result<(Adjoint<'l>, PinnedScratch<'l, f64>)> {
        let _stage = scope!(info, "adjoint");
        let (i, f, scratch) = (self.i, self.i.f, self.scratch);
        let Extents { m2, qm2, ny, .. } = self.e;
        let (h_mo, b_mo, strings, work_len) = (self.h_mo, self.b_mo, self.strings, self.work_len);
        let (weights, _, vectors) = i.average;
        let Ends {
            held,
            end,
            work,
            pc,
            host_work,
            host,
            ..
        } = ends;
        let dev = |span| scratch.device(GPU0, span);
        let mut sigma = spans.sigma.carve(scratch, GPU0);
        let mut zc_dev = dev(spans.zc);
        io = up(held, io, &i.lagrangian.zc[..m2], &mut zc_dev)?;
        let z_c = part(&zc_dev, 0, m2);
        let stream = held.gpu(GPU0).stream();
        let mut back = end.take();
        for (from, to) in [
            (&h_mo, &mut host.h_mo),
            (&b_mo, &mut host.b_mo),
            (&vectors, &mut host.roots),
        ] {
            io = turn_read!(stream.download(io, from)?)?;
            to[..from.len()].copy_from_slice(&io[..from.len()]);
        }
        let mut adjoint = spans.adjoint.map(dev);
        let mut arrays = spans.arrays.map(dev);
        {
            let gpu = held.gpu(GPU0);
            let [h_bar, bar, y, w_act] = &mut adjoint;
            for (buf, l) in [(&mut *h_bar, m2), (&mut *bar, qm2), (&mut *y, ny)] {
                gpu.stream().zero(&mut part_mut(buf, 0, l))?;
            }
            let [builders, bars] = &mut arrays;
            qd_adjoint(
                gpu,
                f,
                weights,
                (h_mo, b_mo),
                strings,
                (&vectors, Parity::None),
                |built, energy_bars, onto, handoff, host, scratch| {
                    let bars = (energy_bars, onto, handoff);
                    walk_back(gpu, f, (built, i.w), bars, (host, scratch), pc.as_mut())
                },
                (builders, bars),
                (
                    &mut part_mut(h_bar, 0, m2),
                    &mut part_mut(bar, 0, qm2),
                    &mut part_mut(y, 0, ny),
                ),
                &mut back,
                &mut part_mut(work, 0, work_len),
            )?;
            zc::adjoint(
                gpu,
                f,
                (h_mo, b_mo),
                (&mut sigma, strings),
                (weights, vectors),
                z_c,
                (
                    &mut part_mut(h_bar, 0, m2),
                    &mut part_mut(bar, 0, qm2),
                    &mut part_mut(y, 0, ny),
                    w_act,
                ),
                (&mut back, &mut **host_work),
                &mut part_mut(work, 0, work_len),
            )?;
            io = turn_read!(gpu.stream().download(io, &part(y, 0, ny))?)?;
            host.y.copy_from_slice(&io[..ny]);
        }
        *end = back;
        let left = Adjoint {
            sigma,
            zc: zc_dev,
            adjoint,
        };
        Ok((left, io))
    }

    /// Takes the kept ḣ, Ḃ and ċ and Q onto gpu0 and the three onto the
    /// Cartesians' stacks, 𝔞^C's zeroed.
    pub(super) fn kept(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        mut io: PinnedScratch<'l, f64>,
        spans: KeptSpans,
    ) -> Result<(KeptStacks<'l>, PinnedScratch<'l, f64>)> {
        let (scratch, held, host) = (self.scratch, &mut *ends.held, &mut *ends.host);
        let Extents {
            m2, qm2, x, k, ny, ..
        } = self.e;
        let ([h_dot, b_dot, c_dot, _, _], rows, _) = self.i.kept;
        let dev = |span| scratch.device(GPU0, span);
        let [mut h_dev, mut b_dev, mut c_dev] = spans.kept.map(dev);
        for (from, to) in [
            (h_dot, &mut h_dev),
            (b_dot, &mut b_dev),
            (c_dot, &mut c_dev),
        ] {
            io = up(held, io, from, to)?;
        }
        for cart in 0..x {
            for coordinate in 0..k {
                host.q[coordinate + k * cart] = rows[coordinate * x + cart];
            }
        }
        let mut to_cartesian = dev(spans.q);
        io = up(held, io, &host.q[..k * x], &mut to_cartesian)?;
        let q_at = part(&to_cartesian, 0, k * x);
        let mut stacks = spans.stacks.map(dev);
        let mut first_order = spans.first.map(dev);
        let gpu = held.gpu(GPU0);
        for ((stack, from), l) in stacks[..3]
            .iter_mut()
            .zip([&h_dev, &b_dev, &c_dev])
            .zip([m2, qm2, ny])
        {
            let onto = &mut part_mut(stack, 0, x * l);
            gpu.stream().zero(onto)?;
            accumulate(gpu, (q_at, k), (0, k), (part(from, 0, k * l), l), onto)?;
        }
        for (stack, l) in first_order.iter_mut().zip([m2, qm2, ny]) {
            gpu.stream().zero(&mut part_mut(stack, 0, x * l))?;
        }
        let left = KeptStacks {
            h: h_dev,
            b: b_dev,
            c: c_dev,
            to_cartesian,
            stacks,
            first: first_order,
        };
        Ok((left, io))
    }

    /// Stage 3: the QD product along the kept t_A at W and z^c, a run of
    /// coordinates at a time, each run's N share and 𝔞^C, then SC's
    /// empty-perturber reports handed to `refuse`.
    pub(super) fn product(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        adjoint: &mut Adjoint<'l>,
        kept: &mut KeptStacks<'l>,
        products: Span<f64>,
        refuse: impl FnOnce(&[QdEmptyReport]) -> Status,
    ) -> Result<Product> {
        let _stage = scope!(info, "product");
        let (i, f, width, work_len) = (self.i, self.i.f, self.width, self.work_len);
        let Extents {
            m2,
            qm2,
            x,
            k,
            r,
            ny,
            dim,
            len,
            ..
        } = self.e;
        let (weights, _, vectors) = i.average;
        let c_dot = i.kept.0[2];
        let Ends {
            held,
            end,
            work,
            pc,
            host_work,
            host,
            ..
        } = ends;
        let to_cartesian = part(&kept.to_cartesian, 0, k * x);
        let at = At {
            f,
            integrals: (self.h_mo, self.b_mo),
            average: (weights, vectors),
            wz: (i.w, part(&adjoint.zc, 0, m2)),
            strings: self.strings,
        };
        let mut products = self.scratch.device(GPU0, products);
        let mut reports: Vec<QdEmptyReport> = Vec::new();
        let mut n_share: Option<QdNShare> = None;
        let mut omega = Vec::new();
        for start in (0..k).step_by(width) {
            let w = width.min(k - start);
            let gpu = held.gpu(GPU0);
            let got = qd_hessian_product(
                gpu,
                at,
                &mut adjoint.sigma,
                (
                    part(&kept.h, start * m2, w * m2),
                    part(&kept.b, start * qm2, w * qm2),
                    part(&kept.c, start * ny, w * ny),
                    (self.moving.as_ref()).map(|(_, kept)| &kept.slot[start * r..(start + w) * r]),
                ),
                &mut part_mut(&mut products, 0, w * (len + ny)),
                (&mut *end, &mut **host_work, self.pool),
                (&mut part_mut(work, 0, work_len), pc.as_mut()),
            )?;
            {
                reports.extend(got.0);
                omega.extend(got.1);
            }
            // 𝔞^C's ẏ is the raw one, past the products.
            let fields = [(0, m2), (w * m2, qm2), (w * len, ny)];
            for (stack, (at, l)) in kept.first.iter_mut().zip(fields) {
                accumulate(
                    gpu,
                    (to_cartesian, k),
                    (start, w),
                    (part(&products, at, w * l), l),
                    &mut part_mut(stack, 0, x * l),
                )?;
            }
            let share = qd_n_share(
                gpu,
                f,
                part(&products, 0, w * len),
                ((&host.roots[..ny], &host.y[..ny]), dim),
                &c_dot[start * ny..(start + w) * ny],
                &mut *end,
            )?;
            match n_share.as_mut() {
                Some(all) => {
                    all.rows.extend(share.rows);
                    all.koo.extend(share.koo);
                }
                None => n_share = Some(share),
            }
        }
        let n_share =
            n_share.ok_or_else(|| Error::config(format!("{}: no coordinates", i.name)))?;
        refuse(&reports)?;
        Ok(Product { n_share, omega })
    }
}
