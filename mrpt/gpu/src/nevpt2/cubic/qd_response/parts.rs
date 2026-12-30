//! [`qd_response`](super::qd_response())'s parts past k = 3 (its stage 6):
//! the host stacks taken onto the Cartesians projected onto the
//! coordinates' span (the one-root `parts`' "The projected Cartesians"),
//! each root's RDMs and Fock matrices at its one-hot weights, and
//! [`qd_body`] over them.

use fb_ci::rdm::rdm12;
use fb_ci::sigma::{Layout as CiLayout, Sigma};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_mcscf::adjoint_xy::Skeleton;
use fb_mcscf::derivative::Point as DerivativePoint;
use fb_mcscf::df_cubic::K2Inputs;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;

use super::calls::{At, Slotted, qd_cubic_product};
use super::spans::RootSpans;
use super::stages::{Ends, Line};
use super::{GPU0, Inputs as RunInputs, PcEnds, expand, up};
use crate::nevpt2::cubic::qd_body::{self, qd_body};
use crate::nevpt2::cubic::qd_dynamic;

/// What [`parts`] reads beside the caller's inputs.
pub(super) struct Inputs<'a> {
    /// The metric and M¹ on gpu0; S^x and h^x on the host.
    pub(super) fit: (Part<'a, f64>, Part<'a, f64>),
    pub(super) first: (&'a [f64], &'a [f64]),
    /// h_MO, B_MO and the roots, and the Lagrangian's z^c, on gpu0.
    pub(super) point: (Part<'a, f64>, Part<'a, f64>, Part<'a, f64>),
    pub(super) zc: Part<'a, f64>,
    pub(super) strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    /// The core energy and the active-space integrals; the average's Fock
    /// matrices, γ and Γ.
    pub(super) active: (f64, &'a ActiveSpaceInto<'a>),
    pub(super) fock: &'a Matrices<'a>,
    pub(super) rdms: (Part<'a, f64>, Part<'a, f64>),
    /// The kept κ and κ_nr, and z^c,A and (Z, {z_r}, Θ)^A with ζ^A at the
    /// equal pairs, a coordinate's column after another.
    pub(super) kappa: (&'a [f64], &'a [f64]),
    pub(super) solved: (&'a [f64], &'a [f64]),
    /// θ^A, an equal pair a coordinate.
    pub(super) turned: &'a [f64],
    /// μ^A, a root a coordinate, at dynamic weights.
    pub(super) mu: &'a [f64],
}

/// The tenants [`parts`] takes, ḣ, Ḃ and ċ, 𝔞^C and N's adjoint already in
/// them, the rest its own; `io` the pinned end the copies go through.
pub(super) struct Tenants<'l> {
    pub(super) stacks: [DeviceScratch<'l, f64>; 6],
    pub(super) first: [DeviceScratch<'l, f64>; 3],
    pub(super) adjoint: [DeviceScratch<'l, f64>; 4],
    pub(super) roots: Vec<RootSpans>,
    pub(super) io: PinnedScratch<'l, f64>,
    pub(super) call: CallTenants<'l>,
}

/// The tenants the body's call takes: the spare sigma, a line's cubic
/// product's scratch and its pinned end, the chunk's pinned end and the
/// body's layout.
pub(super) struct CallTenants<'l> {
    pub(super) sigma: Sigma<'l>,
    pub(super) line: DeviceScratch<'l, f64>,
    pub(super) h_line: Option<PinnedScratch<'l, f64>>,
    pub(super) h_chunk: Option<PinnedScratch<'l, f64>>,
    pub(super) body: qd_body::Spans,
}

/// A root's F^I, F^A, F and g on gpu0, and its γ and Γ.
type RootTenants<'l> = ([DeviceScratch<'l, f64>; 4], [DeviceScratch<'l, f64>; 2]);

/// The twelve parts onto zeros in `out`, over the projected Cartesians
/// and not yet projected themselves; returns the product's raw asymmetry.
///
/// `ends`' host arrays hold the Lagrangian's packed (Z, {z_r}, Θ), Θ the
/// rotating pairs' then zeros, and the shares. The stages, in order: the
/// host stacks ([`Stage::stacks`]), the average's RDMs, each root's with
/// its Fock matrices ([`Stage::built`]), every point ([`Stage::points`])
/// and the body over them ([`Stage::body`]).
///
/// # Errors
/// An upload's, a download's or a read's failure, the RDMs',
/// [`fock::build`]'s and [`qd_body`]'s.
pub(super) fn parts<'l>(
    line: &Line<'_, 'l, '_>,
    i: &Inputs<'_>,
    t: Tenants<'l>,
    ends: &mut Ends<'_, '_, 'l, '_, '_>,
    out: [&mut [f64]; 12],
) -> Result<f64> {
    let _parts = scope!(info, "parts");
    let at = Places::new(line.i, &line.pairs);
    let stage = Stage { line, i, at };
    let Tenants {
        mut stacks,
        first,
        adjoint,
        roots,
        io,
        call,
    } = t;
    let io = stage.stacks(ends, io, &mut stacks)?;

    // The average's RDMs, then each root's with its Fock matrices.
    let a = stage.at.a;
    let average_rdms = &mut ends.host.rdms[..a * a + a.pow(4)];
    let io = down(ends.held, io, i.rdms.0, i.rdms.1, average_rdms)?;
    let (one_hot, mut carved) = stage.carve(roots);
    let (built, _io) = stage.built(ends, io, &mut carved, &one_hot)?;
    let points = stage.points(&built, &one_hot);
    let on = OnDevice::new(&stage.at, &stacks, &first, &adjoint);
    stage.body(ends, call, &points, on, out)
}

/// The extents [`parts`]' stages share, and where the pairs of each kind
/// are among every pair.
struct Places {
    /// `n_mo`, `n_act` and `n_core`; the Cartesians.
    m: usize,
    a: usize,
    nc: usize,
    x: usize,
    /// `n_mo²` and `n_aux n_mo²`.
    m2: usize,
    qm2: usize,
    /// The roots, every root's determinants and the packed pairs.
    r: usize,
    ny: usize,
    count: usize,
    /// Every pair of roots; the orbital and CI rows; a column's rows, and
    /// the operator's, with the rotating pairs alone.
    n_pairs: usize,
    cas: usize,
    per: usize,
    size: usize,
    /// The rotating pairs' places among every pair, and the equal ones'.
    turning: Vec<usize>,
    equal: Vec<usize>,
}

impl Places {
    /// The extents of `run` at its orbital `pairs`.
    fn new(run: &RunInputs<'_>, pairs: &Pairs) -> Self {
        let (f, (_, n_atom)) = (run.f, run.at);
        let (m, a, nc, x) = (f.n_mo(), f.counts.act, f.counts.core, 3 * n_atom);
        let (m2, qm2) = (m * m, f.counts.aux * m * m);
        let (weights, _, vectors) = run.average;
        let (r, ny, count) = (weights.len(), vectors.len(), pairs.count());
        let n_pairs = r * (r - 1) / 2;
        let (cas, per) = (count + ny, count + ny + n_pairs);
        // Where the pairs of each kind are among every pair, the multipliers'
        // and the CP columns' Θ the rotating ones' alone.
        let of = |kind: bool| {
            let every = rotating_pairs(weights).enumerate();
            let places: Vec<usize> =
                (every.filter(|(_, r)| *r == kind).map(|(at, _)| at)).collect();
            places
        };
        let (turning, equal) = (of(true), of(false));
        let size = cas + turning.len();
        Self {
            m,
            a,
            nc,
            x,
            m2,
            qm2,
            r,
            ny,
            count,
            n_pairs,
            cas,
            per,
            size,
            turning,
            equal,
        }
    }
}

/// A root's Fock matrices and its γ and Γ on gpu0.
struct Built<'c> {
    fock: Matrices<'c>,
    rdms: (Part<'c, f64>, Part<'c, f64>),
}

/// Each root's point at its one-hot weights, and the average's.
struct Points<'b> {
    each: Vec<DerivativePoint<'b>>,
    average: DerivativePoint<'b>,
}

/// The stacks on gpu0 the body reads: N's adjoint (h̄, Λ, y), 𝔞^C, the
/// Cartesians' ḣ, Ḃ, ċ, κ and κ_nr, and z^c,C.
struct OnDevice<'a> {
    adjoint: (Part<'a, f64>, Part<'a, f64>, Part<'a, f64>),
    first: (Part<'a, f64>, Part<'a, f64>, Part<'a, f64>),
    stacks: [Part<'a, f64>; 5],
    zcs: Part<'a, f64>,
}

impl<'a> OnDevice<'a> {
    /// The parts of `stacks`, `first` and `adjoint` at `at`'s extents.
    fn new(
        at: &Places,
        stacks: &'a [DeviceScratch<'_, f64>; 6],
        first: &'a [DeviceScratch<'_, f64>; 3],
        adjoint: &'a [DeviceScratch<'_, f64>; 4],
    ) -> Self {
        let Places { x, m2, qm2, ny, .. } = *at;
        let [h_dot, b_dot, c_dot, kappa_dev, nr_dev, zcs] = stacks;
        let [f_h, f_l, f_y] = first;
        let [h_bar, bar, y, _] = adjoint;
        Self {
            adjoint: (part(h_bar, 0, m2), part(bar, 0, qm2), part(y, 0, ny)),
            first: (
                part(f_h, 0, x * m2),
                part(f_l, 0, x * qm2),
                part(f_y, 0, x * ny),
            ),
            stacks: [
                part(h_dot, 0, x * m2),
                part(b_dot, 0, x * qm2),
                part(c_dot, 0, x * ny),
                part(kappa_dev, 0, x * m2),
                part(nr_dev, 0, x * m2),
            ],
            zcs: part(zcs, 0, x * m2),
        }
    }
}

/// What [`parts`]' stages read: the entry's line, the solves' inputs and
/// the extents.
struct Stage<'s, 'a, 'l, 'p> {
    line: &'s Line<'a, 'l, 'p>,
    i: &'s Inputs<'s>,
    at: Places,
}

impl<'l> Stage<'_, '_, 'l, '_> {
    /// The host stacks onto the projected Cartesians, Σ_i Q_ix s_i, and
    /// the CP columns Σ_y P_xy λ_y, then κ, κ_nr and z^c,C up into
    /// `stacks` through `io`, handed back.
    fn stacks(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        mut io: PinnedScratch<'l, f64>,
        stacks: &mut [DeviceScratch<'l, f64>; 6],
    ) -> Result<PinnedScratch<'l, f64>> {
        let (run, pairs, i) = (self.line.i, &self.line.pairs, self.i);
        let Places {
            m,
            x,
            m2,
            ny,
            count,
            n_pairs,
            cas,
            per,
            size,
            ref turning,
            ref equal,
            ..
        } = self.at;
        let (held, h) = (&mut *ends.held, &mut *ends.host);
        let rows = run.kept.1;
        let k = rows.len() / x;
        for e in 0..x * x {
            let (u, v) = (e / x, e % x);
            h.p[e] = (0..k).map(|c| rows[c * x + u] * rows[c * x + v]).sum();
        }
        let rotating = |e: usize| {
            let (pp, qq) = (e % m, e / m);
            pp != qq && pairs.position(pp.max(qq), pp.min(qq)).is_some()
        };
        let (kappa, kept_nr) = i.kappa;
        let (zc, z) = i.solved;
        let nr = |c: usize, l: usize| f64::from(u8::from(rotating(l))) * kappa[c * m2 + l];
        let oo = |c: usize, l: usize| kappa[c * m2 + l] - nr(c, l);
        expand(rows, x, (m2, nr), &mut h.kappa_nr);
        expand(rows, x, (m2, oo), &mut h.kappa_oo);
        expand(rows, x, (m2, |c, l| zc[c * m2 + l]), &mut h.zc);
        let solved =
            |c: usize, l: usize| z[c * per + if l < cas { l } else { cas + turning[l - cas] }];
        expand(rows, x, (size, solved), &mut h.z);
        let rotates = |p: usize| turning.binary_search(&p).is_ok();
        let zeta = |c: usize, p: usize| {
            if rotates(p) {
                0.0
            } else {
                z[c * per + cas + p]
            }
        };
        expand(rows, x, (n_pairs, zeta), &mut h.zeta);
        let from = [run.cp.0, run.cp.1, run.cp.2];
        for ((column, l), into) in (from.into_iter().zip([count, ny, turning.len()])).zip(&mut h.cp)
        {
            expand(&h.p, x, (l, |c, e| column[c * l + e]), into);
        }
        let [orbital, ci, theta] = &h.cp;
        // Every pair's θ^x past the packed columns' orbital and CI parts.
        let own = |c: usize, e: usize| i.turned[c * equal.len() + e];
        expand(rows, x, (equal.len(), own), &mut h.turned);
        for (c, column) in h.packed.chunks_mut(per).enumerate() {
            column[..count].copy_from_slice(&orbital[c * count..][..count]);
            column[count..cas].copy_from_slice(&ci[c * ny..][..ny]);
            for (places, theta) in [(turning, &theta[..]), (equal, &h.turned[..])] {
                for (e, at) in places.iter().enumerate() {
                    column[cas + at] = theta[c * places.len() + e];
                }
            }
        }
        let [_, _, _, kappa_dev, nr_dev, zcs] = stacks;
        for (stack, into) in [(kappa, kappa_dev), (kept_nr, nr_dev)] {
            expand(rows, x, (m2, |c, l| stack[c * m2 + l]), &mut h.kappa);
            io = up(held, io, &h.kappa[..x * m2], into)?;
        }
        up(held, io, &h.zc[..x * m2], zcs)
    }

    /// Each root's one-hot weights, and its tenants of `roots` carved.
    fn carve(&self, roots: Vec<RootSpans>) -> (Vec<Vec<f64>>, Vec<RootTenants<'l>>) {
        let (r, scratch) = (self.at.r, self.line.scratch);
        (
            (0..r)
                .map(|root| (0..r).map(|s| f64::from(u8::from(s == root))).collect())
                .collect(),
            (roots.into_iter())
                .map(|(matrices, rdms)| {
                    let dev = |span| scratch.device(GPU0, span);
                    (matrices.map(dev), rdms.map(dev))
                })
                .collect(),
        )
    }

    /// Each root's RDMs at its one-hot weights and its Fock matrices into
    /// `carved`, the RDMs read to the host past the average's through
    /// `io`, handed back.
    fn built<'c>(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        mut io: PinnedScratch<'l, f64>,
        carved: &'c mut [RootTenants<'l>],
        one_hot: &[Vec<f64>],
    ) -> Result<(Vec<Built<'c>>, PinnedScratch<'l, f64>)> {
        let (run, i) = (self.line.i, self.i);
        let Places {
            m,
            a,
            nc,
            m2,
            r,
            count,
            ..
        } = self.at;
        let ((dims, _), manager) = (run.at, run.manager);
        let (_, _, vectors) = run.average;
        let (held, work) = (&mut *ends.held, &mut ends.work);
        let (a2, a4) = (a * a, a.pow(4));
        let root_rdms = &mut ends.host.rdms[a2 + a4..];
        #[expect(
            clippy::disallowed_methods,
            reason = "a root's matrices, a few of them"
        )]
        let mut built = Vec::with_capacity(r);
        for (((matrices, rdms), weights), host) in
            (carved.iter_mut().zip(one_hot)).zip(root_rdms.chunks_mut(a2 + a4))
        {
            let [gamma, gamma2] = rdms;
            rdm12(
                held.gpu(GPU0),
                i.strings,
                CiLayout::Full,
                weights,
                &vectors,
                &mut part_mut(gamma, 0, a2),
                &mut part_mut(gamma2, 0, a4),
                &mut *work,
            )?;
            let at = (part(gamma, 0, a2), part(gamma2, 0, a4));
            let [inactive, active, generalized, gradient] = matrices;
            let mut fock = Matrices {
                inactive: part_mut(inactive, 0, m2),
                active: part_mut(active, 0, m2),
                generalized: part_mut(generalized, 0, m2),
                gradient: part_mut(gradient, 0, count),
            };
            (_, io) = fock::build(
                manager,
                (dims, run.bases.0),
                held,
                (run.build.1, run.build.0, m),
                (nc, a),
                i.active,
                at,
                (&mut *work, io),
                &mut fock,
            )?;
            io = down(held, io, at.0, at.1, host)?;
            built.push(Built { fock, rdms: at });
        }
        Ok((built, io))
    }

    /// Each root's point over `built` at its one-hot weights, and the
    /// average's.
    fn points<'b>(&'b self, built: &'b [Built<'b>], one_hot: &'b [Vec<f64>]) -> Points<'b> {
        let (run, i) = (self.line.i, self.i);
        let Places { a, m2, .. } = self.at;
        let (weights, _, vectors) = run.average;
        let a2 = a * a;
        let integrals = (
            part(&i.active.1.ppaa, 0, m2 * a2),
            part(&i.active.1.papa, 0, m2 * a2),
        );
        let (c_ao, h_ao) = run.build;
        let derivative_point = |fock, rdms, weights| DerivativePoint {
            c: c_ao,
            h: h_ao,
            fock,
            integrals,
            rdms,
            roots: vectors,
            weights,
        };
        Points {
            each: (built.iter().zip(one_hot))
                .map(|(root, weights)| derivative_point(&root.fock, root.rdms, weights))
                .collect(),
            average: derivative_point(i.fock, i.rdms, weights),
        }
    }

    /// A line's cubic product at the point, W and z^c through `line` and
    /// `h_line`, SC's or PC's, the closure the bodies take.
    #[expect(
        clippy::type_complexity,
        reason = "the bodies' closures' own arguments"
    )]
    fn cubic<'c>(
        &'c self,
        line: &'c mut DeviceScratch<'l, f64>,
        h_line: &'c mut Option<PinnedScratch<'l, f64>>,
        mut pc: Option<&'c mut PcEnds<'_, 'l>>,
    ) -> impl FnMut(
        &GpuResources,
        (&mut Sigma<'_>, &mut [f64]),
        Slotted<'_, '_, '_, '_>,
        &mut PartMut<'_, f64>,
        &mut [f64],
    ) -> Status {
        let (run, i) = (self.line.i, self.i);
        let (weights, _, vectors) = run.average;
        let (h_mo, b_mo, _) = i.point;
        let at = At {
            f: run.f,
            integrals: (h_mo, b_mo),
            average: (weights, vectors),
            wz: (run.w, i.zc),
            strings: i.strings,
        };
        move |gpu, (spare, work), l, g, p_ddot| {
            qd_cubic_product(
                gpu,
                at,
                (spare, l, g, p_ddot),
                (&mut *h_line, work),
                (&mut *line, pc.as_deref_mut()),
            )
        }
    }

    /// The twelve parts onto zeros in `out` by [`qd_body`], at dynamic
    /// weights [`qd_dynamic::body`], over `points`, the stacks `on` gpu0
    /// and each line's cubic product in `call`'s tenants; returns the
    /// product's raw asymmetry.
    fn body(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        call: CallTenants<'l>,
        points: &Points<'_>,
        on: OnDevice<'_>,
        mut out: [&mut [f64]; 12],
    ) -> Result<f64> {
        let (run, i, scratch) = (self.line.i, self.i, self.line.scratch);
        let (at, mut call) = (&self.at, call);
        let (x, a2, size) = (at.x, at.a * at.a, at.size);
        let (f, (dims, _), manager) = (run.f, run.at, run.manager);
        let (weights, rows, h) = (run.average.0, run.kept.1, &mut *ends.host);
        let lambda = &h.packed[..x * at.per];
        let k2_inputs = K2Shared { run, i, lambda, a2 };
        let (each, average) = k2_inputs.over(points, &h.rdms);
        let [orbital, ci, theta] = &h.cp;
        let theta = &theta[..x * at.turning.len()];
        let columns = Columns::new((orbital, ci, theta), (at.count, at.ny), x);
        let mut cubic = self.cubic(&mut call.line, &mut call.h_line, ends.pc.as_mut());
        // The body adds onto the parts.
        out.iter_mut().for_each(|p| p.fill(0.0));
        let mut tenants = call.body.carve(scratch);
        let (eri, build) = (
            (dims, run.bases),
            (run.build, i.fit, (i.first, run.charges)),
        );
        let point = (i.point, (weights, (&mut call.sigma, i.strings)));
        let [h_dot, b_dot, c_dot, kappa_dev, nr_dev] = on.stacks;
        let stacks = (
            on.adjoint,
            on.first,
            (h_dot, b_dot, c_dot, kappa_dev, nr_dev),
            on.zcs,
        );
        let pieces = Skeleton {
            phi: &mut h.phi,
            density: &mut h.density,
            weight: &mut h.weight,
            w: &mut h.w,
        };
        let skeleton = (pieces, &mut h.raw[..]);
        let to = (&mut ends.end, &mut call.h_chunk, &mut *ends.host_work);
        let (held, relaxed) = (&mut *ends.held, &mut *ends.relaxed);
        let k2 = (&average, &each[..], &columns);
        let (lambdas, kappa) = (&h.z[..x * size], (&h.kappa_nr[..], &h.kappa_oo[..]));
        let (z, x_n) = (&h.lagrangian[..size], run.lagrangian.x);
        let (asymmetry, _, _) = match &run.dynamic {
            None => qd_body(
                &mut tenants,
                f,
                manager,
                eri,
                held,
                build,
                point,
                stacks,
                (
                    &[],
                    |gpu: &GpuResources,
                     ends: (&mut Sigma<'_>, &mut [f64]),
                     (h, b, c): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
                     g: &mut PartMut<'_, f64>| {
                        cubic(gpu, ends, (h, b, c, None), g, &mut [])
                    },
                ),
                to,
                skeleton,
                relaxed,
                k2,
                (run.w, z, run.lagrangian.zeta),
                (lambdas, &h.zeta, kappa, &h.shares, x_n),
                &[],
                out,
                &mut h.total,
            )?,
            Some(dynamic) => {
                let back = dynamic.back(i.mu, rows, x);
                qd_dynamic::body(
                    &mut tenants,
                    f,
                    manager,
                    eri,
                    held,
                    build,
                    point,
                    stacks,
                    (&[], cubic),
                    to,
                    skeleton,
                    relaxed,
                    k2,
                    (run.w, z),
                    (lambdas, kappa, &h.shares, x_n),
                    &dynamic.rates(run.average.1, &back, &h.moved),
                    &[],
                    out,
                    &mut h.total,
                )?
            }
        };
        Ok(asymmetry)
    }
}

/// γ then Γ down into `to` through the pinned end `io`, handed back.
fn down<'l>(
    held: &mut Held<'_>,
    mut io: PinnedScratch<'l, f64>,
    gamma: Part<'_, f64>,
    gamma2: Part<'_, f64>,
    to: &mut [f64],
) -> Result<PinnedScratch<'l, f64>> {
    let (to_gamma, to_gamma2) = to.split_at_mut(gamma.len());
    for (from, to) in [(&gamma, to_gamma), (&gamma2, to_gamma2)] {
        io = turn_read!(held.gpu(GPU0).stream().download(io, from)?)?;
        to.copy_from_slice(&io[..to.len()]);
    }
    Ok(io)
}

/// What every point's [`K2Inputs`] share.
struct K2Shared<'a> {
    run: &'a RunInputs<'a>,
    i: &'a Inputs<'a>,
    lambda: &'a [f64],
    a2: usize,
}

impl<'a> K2Shared<'a> {
    /// The inputs at `point`, its γ then Γ `rdms`.
    fn at(&self, point: &'a DerivativePoint<'a>, rdms: &'a [f64]) -> K2Inputs<'a> {
        K2Inputs {
            basis: self.run.bases,
            charges: self.run.charges,
            point,
            active: self.i.active,
            rdms: rdms.split_at(self.a2),
            fit: self.i.fit,
            first: self.i.first,
            lambda: self.lambda,
        }
    }

    /// Each root's inputs and the average's at `points`, `rdms` the
    /// average's γ then Γ and each root's past them.
    fn over(&self, points: &'a Points<'a>, rdms: &'a [f64]) -> (Vec<K2Inputs<'a>>, K2Inputs<'a>) {
        let one = self.a2 + self.a2 * self.a2;
        let (average_rdms, root_rdms) = rdms.split_at(one);
        let each = (points.each.iter().zip(root_rdms.chunks(one)))
            .map(|(point, rdms)| self.at(point, rdms))
            .collect();
        (each, self.at(&points.average, average_rdms))
    }
}
