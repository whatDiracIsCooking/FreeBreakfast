//! [`qd_response`](super::qd_response())'s parts past k = 3 (its stage 6):
//! the host stacks taken onto the Cartesians projected onto the
//! coordinates' span (the one-root `parts`' "The projected Cartesians"),
//! each root's RDMs and Fock matrices at its one-hot weights, and
//! [`qd_body`] over them.

use fb_ci::rdm::rdm12;
use fb_ci::sigma::{Layout as CiLayout, Sigma};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::ActiveSpaceInto;

use super::calls::{At, qd_cubic_product};
use super::spans::RootSpans;
use super::{GPU0, Host, Inputs as RunInputs, PcEnds, expand, up};
use crate::nevpt2::cubic::qd_body::{self, qd_body};
use crate::nevpt2::cubic::qd_dynamic;
use fb_mcscf::adjoint_xy::Skeleton;
use fb_mcscf::derivative::Point as DerivativePoint;
use fb_mcscf::df_cubic::K2Inputs;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::rotating_pairs;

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
/// them, the rest its own.
pub(super) struct Tenants<'l> {
    pub(super) stacks: [DeviceScratch<'l, f64>; 6],
    pub(super) first: [DeviceScratch<'l, f64>; 3],
    pub(super) adjoint: [DeviceScratch<'l, f64>; 4],
    pub(super) roots: Vec<RootSpans>,
    pub(super) line: DeviceScratch<'l, f64>,
    pub(super) h_line: Option<PinnedScratch<'l, f64>>,
    pub(super) h_chunk: Option<PinnedScratch<'l, f64>>,
    pub(super) work: DeviceScratch<'l, f64>,
}

/// The twelve parts onto zeros in `out`, over the projected Cartesians
/// and not yet projected themselves; returns the product's raw asymmetry.
/// `h` holds the Lagrangian's packed (Z, {z_r}, Θ), Θ the rotating pairs'
/// then zeros, and the shares.
///
/// # Errors
/// An upload's, a download's or a read's failure, the RDMs',
/// [`fock::build`]'s and [`qd_body`]'s.
#[allow(
    clippy::too_many_lines,
    reason = "the host stacks, each root's matrices, the body's inputs and the call, in order"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the run's inputs, the point's, the tenants, the operators, the ends, PC's, the parts and the host arrays"
)]
pub(super) fn parts<'l>(
    held: &mut Held<'_>,
    (run, pairs): (&RunInputs<'_>, &Pairs),
    i: &Inputs<'_>,
    (t, body, scratch): (Tenants<'l>, qd_body::Spans, &'l Lease<'_>),
    (relaxed, sigma): (&mut RelaxedHessian<'_, '_>, &mut Sigma<'_>),
    (mut io, end, host_work): (
        PinnedScratch<'l, f64>,
        &mut Option<PinnedScratch<'l, f64>>,
        &mut [f64],
    ),
    mut pc: Option<&mut PcEnds<'_, '_>>,
    mut out: [&mut [f64]; 12],
    h: &mut Host,
) -> Result<f64> {
    let _parts = scope!(info, "parts");
    let (f, (dims, n_atom), manager) = (run.f, run.at, run.manager);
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
        #[allow(clippy::disallowed_methods, reason = "a place a pair")]
        let places: Vec<usize> = (every.filter(|(_, r)| *r == kind).map(|(at, _)| at)).collect();
        places
    };
    let (turning, equal) = (of(true), of(false));
    let size = cas + turning.len();
    let Tenants {
        mut stacks,
        first,
        adjoint,
        roots,
        mut line,
        mut h_line,
        mut h_chunk,
        mut work,
    } = t;

    // The host stacks onto the projected Cartesians: Σ_i Q_ix s_i, and
    // the CP columns Σ_y P_xy λ_y.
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
    let solved = |c: usize, l: usize| z[c * per + if l < cas { l } else { cas + turning[l - cas] }];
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
    for ((column, l), into) in (from.into_iter().zip([count, ny, turning.len()])).zip(&mut h.cp) {
        expand(&h.p, x, (l, |c, e| column[c * l + e]), into);
    }
    let [orbital, ci, theta] = &h.cp;
    let columns = Columns::new((orbital, ci, &theta[..x * turning.len()]), (count, ny), x);
    // Every pair's θ^x past the packed columns' orbital and CI parts.
    let own = |c: usize, e: usize| i.turned[c * equal.len() + e];
    expand(rows, x, (equal.len(), own), &mut h.turned);
    for (c, column) in h.packed.chunks_mut(per).enumerate() {
        column[..count].copy_from_slice(&orbital[c * count..][..count]);
        column[count..cas].copy_from_slice(&ci[c * ny..][..ny]);
        for (places, theta) in [(&turning, &theta[..]), (&equal, &h.turned[..])] {
            for (e, at) in places.iter().enumerate() {
                column[cas + at] = theta[c * places.len() + e];
            }
        }
    }
    let [_, _, _, kappa_dev, nr_dev, zcs] = &mut stacks;
    for (stack, into) in [(kappa, kappa_dev), (kept_nr, nr_dev)] {
        expand(rows, x, (m2, |c, l| stack[c * m2 + l]), &mut h.kappa);
        io = up(held, io, &h.kappa[..x * m2], into)?;
    }
    io = up(held, io, &h.zc[..x * m2], zcs)?;

    // The average's RDMs, then each root's with its Fock matrices.
    let (a2, a4) = (a * a, a.pow(4));
    let (average_rdms, root_rdms) = h.rdms.split_at_mut(a2 + a4);
    io = down(held, io, i.rdms, average_rdms)?;
    #[allow(
        clippy::disallowed_methods,
        reason = "a root's tenants and inputs, a few of them on the host"
    )]
    let (one_hot, mut carved): (Vec<Vec<f64>>, Vec<_>) = (
        (0..r)
            .map(|root| (0..r).map(|s| f64::from(u8::from(s == root))).collect())
            .collect(),
        (roots.into_iter())
            .map(|(matrices, rdms)| {
                let dev = |span| scratch.device(GPU0, span);
                (matrices.map(dev), rdms.map(dev))
            })
            .collect(),
    );
    #[allow(
        clippy::disallowed_methods,
        reason = "a root's matrices, a few of them"
    )]
    let mut built = Vec::with_capacity(r);
    for (((matrices, rdms), weights), host) in
        (carved.iter_mut().zip(&one_hot)).zip(root_rdms.chunks_mut(a2 + a4))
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
            &mut work,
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
            (&mut work, io),
            &mut fock,
        )?;
        io = down(held, io, at, host)?;
        built.push((fock, at));
    }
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
    let packed = &h.packed[..x * per];
    #[allow(clippy::disallowed_methods, reason = "a root's inputs, a few of them")]
    let points: Vec<DerivativePoint<'_>> = (built.iter().zip(&one_hot))
        .map(|((fock, rdms), weights)| derivative_point(fock, *rdms, weights))
        .collect();
    let average_point = derivative_point(i.fock, i.rdms, weights);
    let k2_inputs = K2Shared {
        run,
        i,
        lambda: packed,
        a2,
    };
    #[allow(clippy::disallowed_methods, reason = "a root's inputs, a few of them")]
    let each: Vec<K2Inputs<'_>> = (points.iter().zip(root_rdms.chunks(a2 + a4)))
        .map(|(point, rdms)| k2_inputs.at(point, rdms))
        .collect();
    let average = k2_inputs.at(&average_point, average_rdms);

    let [h_dot, b_dot, c_dot, kappa_dev, nr_dev, zcs] = &stacks;
    let device_stacks = (
        part(h_dot, 0, x * m2),
        part(b_dot, 0, x * qm2),
        part(c_dot, 0, x * ny),
        part(kappa_dev, 0, x * m2),
        part(nr_dev, 0, x * m2),
    );
    let [f_h, f_l, f_y] = &first;
    let first_order = (
        part(f_h, 0, x * m2),
        part(f_l, 0, x * qm2),
        part(f_y, 0, x * ny),
    );
    let [h_bar, bar, y, _] = &adjoint;
    let n_adjoint = (part(h_bar, 0, m2), part(bar, 0, qm2), part(y, 0, ny));
    let (h_mo, b_mo, _) = i.point;
    #[allow(
        clippy::type_complexity,
        reason = "the bodies' closures' own arguments"
    )]
    let mut cubic = |gpu: &GpuResources,
                     (spare, work): (&mut Sigma<'_>, &mut [f64]),
                     l: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
                     g: &mut PartMut<'_, f64>,
                     p_ddot: &mut [f64]|
     -> Status {
        let at = At {
            f,
            integrals: (h_mo, b_mo),
            average: (weights, vectors),
            wz: (run.w, i.zc),
            strings: i.strings,
        };
        qd_cubic_product(
            gpu,
            at,
            (spare, l, g, p_ddot),
            (&mut h_line, work),
            (&mut line, pc.as_deref_mut()),
        )
    };
    // The body adds onto the parts.
    out.iter_mut().for_each(|p| p.fill(0.0));
    let mut tenants = body.carve(scratch);
    let build = (run.build, i.fit, (i.first, run.charges));
    let point = (i.point, (weights, (sigma, i.strings)));
    let zcs = part(zcs, 0, x * m2);
    let pieces = Skeleton {
        phi: &mut h.phi,
        density: &mut h.density,
        weight: &mut h.weight,
        w: &mut h.w,
    };
    let (lambdas, kappa) = (&h.z[..x * size], (&h.kappa_nr[..], &h.kappa_oo[..]));
    let (z, x_n) = (&h.lagrangian[..size], run.lagrangian.x);
    let (asymmetry, _, _) = match &run.dynamic {
        None => qd_body(
            &mut tenants,
            f,
            manager,
            (dims, run.bases),
            held,
            build,
            point,
            (n_adjoint, first_order, device_stacks, zcs),
            (
                &[],
                |gpu: &GpuResources,
                 ends: (&mut Sigma<'_>, &mut [f64]),
                 (h, b, c): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
                 g: &mut PartMut<'_, f64>| {
                    cubic(gpu, ends, (h, b, c, None), g, &mut [])
                },
            ),
            (end, &mut h_chunk, host_work),
            (pieces, &mut h.raw),
            relaxed,
            (&average, &each, &columns),
            (run.w, z, run.lagrangian.zeta),
            (lambdas, &h.zeta, kappa, &h.shares, x_n),
            &[],
            out,
            &mut h.total,
        )?,
        Some(dynamic) => {
            let back = dynamic.back(i.mu, (rows, x));
            qd_dynamic::body(
                &mut tenants,
                f,
                manager,
                (dims, run.bases),
                held,
                build,
                point,
                (n_adjoint, first_order, device_stacks, zcs),
                (&[], cubic),
                (end, &mut h_chunk, host_work),
                (pieces, &mut h.raw),
                relaxed,
                (&average, &each, &columns),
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

/// γ then Γ down into `to` through the pinned end `io`, handed back.
fn down<'l>(
    held: &mut Held<'_>,
    mut io: PinnedScratch<'l, f64>,
    rdms: (Part<'_, f64>, Part<'_, f64>),
    to: &mut [f64],
) -> Result<PinnedScratch<'l, f64>> {
    let (gamma, gamma2) = to.split_at_mut(rdms.0.len());
    for (from, to) in [(&rdms.0, gamma), (&rdms.1, gamma2)] {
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
}
