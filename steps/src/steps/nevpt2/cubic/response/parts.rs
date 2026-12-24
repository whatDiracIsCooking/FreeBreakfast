//! `nevpt2_cubic_response`'s parts past k = 3 (the step's doc, stages 8
//! to 10): the coordinates' stacks taken onto the Cartesians projected
//! onto their span, N's adjoint, and `fb_mcscf`'s one-root body over them,
//! in a module of its own beside the body, which would pass its length's
//! cap with it.
//!
//! **The projected Cartesians.** The body takes `3 n_atom` directions, a
//! Cartesian's each, as its integral derivatives' indices are. Along the
//! k coordinates' rows Q (orthonormal), direction x is P e_x, P = QᵀQ, the
//! projector onto their span: a first-order stack over the coordinates is
//! taken onto it as Σ_i Q_ix s_i, and one over the Cartesians (the CP
//! columns λ^x) as Σ_y P_xy s_y. Each part is then projected by P on every
//! index, so it is the cubic over the coordinates' span in Cartesians, and
//! the Cartesian cubic where they span every Cartesian.

use fb_basis::BasisSet;
use fb_ci::rdm::Parity;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::adjoint_xy::Skeleton;
use fb_mcscf::derivative::Point as DerivativePoint;
use fb_mcscf::df_cubic::K2Inputs;
use fb_mcscf::fock::Matrices;
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::nevpt2::adjoint::{Functional, sc_adjoint};
use fb_mcscf::nevpt2::cubic::one_root::one_root;
use fb_mcscf::nevpt2::cubic_product::sc_cubic_product;
use fb_mcscf::nevpt2::cubic_response::z_share::ZShare;
use fb_mcscf::nevpt2::sc_adjoint::class_energies_adjoint;
use fb_mcscf::nevpt2::zc;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;

use super::super::tenants::BATCH;
use super::Nevpt2CubicResponseOutput;
use super::body::up;
use super::cartesian::{PartTenants, expand, project};
use crate::bus::Shared;
use crate::steps::GPU0;

/// The one root's weight.
const WEIGHTS: [f64; 1] = [1.0];

/// What [`parts`] reads: the run's, the point's and the solves'.
pub(super) struct Inputs<'a> {
    pub(super) shared: &'a Shared,
    pub(super) f: &'a Functional,
    pub(super) manager: &'a EriManager,
    pub(super) aux: &'a BasisSet,
    /// C and h_AO, the metric and M¹ on gpu0; S^x and h^x on the host.
    pub(super) build: (Part<'a, f64>, Part<'a, f64>),
    pub(super) fit: (Part<'a, f64>, Part<'a, f64>),
    pub(super) ao: (&'a [f64], &'a [f64]),
    /// The point on gpu0: h_MO, B_MO and the root, the Lagrangian's z^c,
    /// the strings, the core energy and the active-space integrals, the
    /// Fock matrices and the RDMs.
    pub(super) point: (Part<'a, f64>, Part<'a, f64>, Part<'a, f64>),
    pub(super) zc: Part<'a, f64>,
    pub(super) strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    pub(super) active: (f64, &'a ActiveSpaceInto<'a>),
    pub(super) fock: &'a Matrices<'a>,
    pub(super) rdms: (Part<'a, f64>, Part<'a, f64>),
    /// Q's rows, `k × 3 n_atom`; the kept κ and κ_nr, and Z's share, a
    /// coordinate's column after another.
    pub(super) rows: &'a [f64],
    pub(super) kappa: (&'a [f64], &'a [f64]),
    pub(super) share: &'a ZShare,
    /// The Lagrangian's X; the CP columns λ^x, the Cartesians', apart.
    pub(super) x_n: &'a [f64],
    pub(super) cp: (&'a [f64], &'a [f64]),
    /// The pairs.
    pub(super) pairs: &'a Pairs,
}

/// The parts into `out`'s (the module's) from its z^c,A and (Z, z)^A, the stacks ḣ, Ḃ and ċ and 𝔞^C
/// already in `t` ([`PartTenants::start`], [`PartTenants::first_order`]):
/// the host stacks onto the projected Cartesians, N's adjoint at the point
/// (SC's walk, then Φ's at z^c onto it), and the body at k = 3 zero, its
/// total dropped. `io` holds the Lagrangian's (Z, z) at its head.
///
/// # Errors
/// An upload's, a download's or a read's failure, the adjoint's,
/// [`zc::adjoint`]'s and [`one_root`]'s.
///
/// # Panics
/// If `t`'s body is taken twice.
#[allow(
    clippy::too_many_lines,
    reason = "the host stacks, N's adjoint, the body's inputs and the call, in order"
)]
pub(super) fn parts(
    i: &Inputs<'_>,
    held: &mut Held<'_>,
    (t, scratch): (&mut PartTenants<'_>, &Lease<'_>),
    (relaxed, sigma): (&mut RelaxedHessian<'_, '_>, &mut Sigma<'_>),
    (end, io, work): (
        &mut Option<PinnedScratch<'_, f64>>,
        PinnedScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
    ),
    out: &mut Nevpt2CubicResponseOutput,
) -> Result<f64> {
    let _parts = scope!(info, "parts");
    let (f, dims) = (i.f, &i.shared.dims);
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    let (m2, qm2, x) = (m * m, q * m * m, 3 * dims.n_atom);
    let dim = i.point.2.len();
    let count = i.pairs.count();
    let per = count + dim;
    let h = &mut out.host;
    h.multipliers.copy_from_slice(&io[..per]);

    // The host stacks onto the projected Cartesians: Σ_i Q_ix s_i, and
    // the CP columns Σ_y P_xy λ_y.
    let rows = i.rows;
    let k = rows.len() / x;
    for e in 0..x * x {
        let (u, v) = (e / x, e % x);
        h.p[e] = (0..k).map(|c| rows[c * x + u] * rows[c * x + v]).sum();
    }
    let rotating = |e: usize| {
        let (pp, qq) = (e % m2 % m, e % m2 / m);
        pp != qq && i.pairs.position(pp.max(qq), pp.min(qq)).is_some()
    };
    let (kappa, kept_nr) = i.kappa;
    let nr = |c: usize, l: usize| f64::from(u8::from(rotating(l))) * kappa[c * m2 + l];
    let oo = |c: usize, l: usize| kappa[c * m2 + l] - nr(c, l);
    expand(rows, x, (m2, nr), &mut h.kappa_nr);
    expand(rows, x, (m2, oo), &mut h.kappa_oo);
    let (zc, z) = (&out.zc[..], &out.z[..]);
    expand(rows, x, (m2, |c, l| zc[c * m2 + l]), &mut h.zc);
    expand(rows, x, (per, |c, l| z[c * per + l]), &mut h.z);
    let s = i.share;
    let shares = |c: usize, l: usize| s.joint[c * per + l] + s.frame[c * per + l];
    expand(rows, x, (count, shares), &mut h.shares);
    let (cp_o, cp_c) = i.cp;
    expand(&h.p, x, (count, |c, l| cp_o[c * count + l]), &mut h.cp_o);
    expand(&h.p, x, (dim, |c, l| cp_c[c * dim + l]), &mut h.cp_c);
    let columns = Columns::new(
        (&h.cp_o[..x * count], &h.cp_c[..x * dim], &[]),
        (count, dim),
        x,
    );
    for (c, column) in h.lambda.chunks_mut(per).enumerate() {
        columns.pack(c, column);
    }
    let mut io = io;
    let [_, _, _, kappa_dev, kappa_nr_dev, zcs] = &mut t.stacks;
    expand(rows, x, (m2, |c, l| kappa[c * m2 + l]), &mut h.kappa);
    io = up(held, io, &h.kappa[..x * m2], kappa_dev)?;
    expand(rows, x, (m2, |c, l| kept_nr[c * m2 + l]), &mut h.kappa);
    io = up(held, io, &h.kappa[..x * m2], kappa_nr_dev)?;
    io = up(held, io, &h.zc[..x * m2], zcs)?;
    let stream = held.gpu(GPU0).stream();
    let gamma = turn_read!(stream.download(io, &i.rdms.0)?)?;
    h.gamma.copy_from_slice(&gamma[..a * a]);
    let gamma2 = turn_read!(stream.download(gamma, &i.rdms.1)?)?;
    h.gamma2.copy_from_slice(&gamma2[..a.pow(4)]);

    // N's adjoint: E_corr's by SC's walk, then Φ's at z^c onto it.
    let (h_mo, b_mo, vector) = i.point;
    let gpu = held.gpu(GPU0);
    {
        let [h_bar, lambda, y, w_act] = &mut t.adjoint;
        let [arrays, bars] = &mut t.arrays;
        let mut own = part_mut(work, 0, work.len());
        sc_adjoint(
            gpu,
            f,
            (h_mo, b_mo),
            i.strings,
            (&vector, Parity::None),
            |built, energy_bars, l, host, scratch| {
                class_energies_adjoint(
                    gpu,
                    &f.counts,
                    &built.blocks(),
                    &built.inputs(),
                    BATCH,
                    energy_bars,
                    l,
                    host,
                    scratch,
                )
            },
            (arrays, bars),
            (
                &mut part_mut(h_bar, 0, m2),
                &mut part_mut(lambda, 0, qm2),
                &mut part_mut(y, 0, dim),
            ),
            end,
            &mut own,
        )?;
        zc::adjoint(
            gpu,
            f,
            (h_mo, b_mo),
            (&mut *sigma, i.strings),
            (&WEIGHTS, vector),
            i.zc,
            (
                &mut part_mut(h_bar, 0, m2),
                &mut part_mut(lambda, 0, qm2),
                &mut part_mut(y, 0, dim),
                w_act,
            ),
            (end, &mut out.work[..]),
            &mut own,
        )?;
    }

    // The body.
    let [h_dot, b_dot, c_dot, kappa_dev, kappa_nr_dev, zcs] = &t.stacks;
    let stacks = (
        part(h_dot, 0, x * m2),
        part(b_dot, 0, x * qm2),
        part(c_dot, 0, x * dim),
        part(kappa_dev, 0, x * m2),
        part(kappa_nr_dev, 0, x * m2),
    );
    let [f_h, f_l, f_y] = &t.first;
    let first = (
        part(f_h, 0, x * m2),
        part(f_l, 0, x * qm2),
        part(f_y, 0, x * dim),
    );
    let [h_bar, lambda, y, _] = &t.adjoint;
    let adjoint = (part(h_bar, 0, m2), part(lambda, 0, qm2), part(y, 0, dim));
    let into = i.active.1;
    let point = DerivativePoint {
        c: i.build.0,
        h: i.build.1,
        fock: i.fock,
        integrals: (
            part(&into.ppaa, 0, m2 * a * a),
            part(&into.papa, 0, m2 * a * a),
        ),
        rdms: i.rdms,
        roots: vector,
        weights: &WEIGHTS,
    };
    #[allow(
        clippy::disallowed_methods,
        reason = "the nuclei's charges, n_atom of them"
    )]
    let charges = point_charges(&i.shared.molecule);
    let input = K2Inputs {
        basis: (&i.shared.basis, i.aux),
        charges: &charges,
        point: &point,
        active: i.active,
        rdms: (&h.gamma, &h.gamma2),
        fit: i.fit,
        first: i.ao,
        lambda: &h.lambda[..x * per],
    };
    let (line, h_line) = (&mut t.line, &mut t.h_line);
    let (strings, zc_point) = (i.strings, i.zc);
    let cubic = |gpu: &GpuResources,
                 (spare, w): (&mut Sigma<'_>, &mut [f64]),
                 l: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
                 g: &mut PartMut<'_, f64>|
     -> Status {
        sc_cubic_product(
            gpu,
            f,
            (h_mo, b_mo),
            (spare, strings),
            vector,
            zc_point,
            BATCH,
            l,
            g,
            (&mut *h_line, w),
            line,
        )
        .map(|_| ())
    };
    let mut body = (t.body.take().expect("the parts' body is carved once")).carve(scratch);
    // The body adds onto the parts.
    out.parts.iter_mut().for_each(|p| p.fill(0.0));
    let [p0, p1, p2, p3, p4, p5, p6, p7] = &mut out.parts;
    let (asymmetry, _, _) = one_root(
        &mut body,
        f,
        i.manager,
        (&dims.eri, (&i.shared.basis, i.aux)),
        held,
        (i.build, i.fit, (i.ao, &charges)),
        ((h_mo, b_mo, vector), (sigma, strings)),
        (adjoint, first, stacks, part(zcs, 0, x * m2)),
        (&[], cubic),
        (end, &mut t.h_chunk, &mut out.work[..]),
        (
            Skeleton {
                phi: &mut h.phi,
                density: &mut h.density,
                weight: &mut h.weight,
                w: &mut h.w,
            },
            &mut h.raw,
        ),
        (relaxed, (&input, &columns), &h.multipliers[..per]),
        (&h.z, (&h.kappa_nr, &h.kappa_oo), &h.shares, i.x_n),
        (&h.zero, &h.zero),
        [p0, p1, p2, p3, p4, p5, p6, p7].map(|p| &mut p[..]),
        &mut h.total,
    )?;
    for part in &mut out.parts {
        project(part, &h.p, x, &mut h.next);
    }
    Ok(asymmetry)
}
