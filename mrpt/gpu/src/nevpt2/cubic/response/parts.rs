//! [`response`](super::response)'s parts past k = 3 (its stages 8 to
//! 10): the coordinates' stacks taken onto the Cartesians projected onto
//! their span, N's adjoint, and [`one_root`] over them.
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
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::v_potential_en::PointCharge;
use fb_mcscf::adjoint_xy::Skeleton;
use fb_mcscf::derivative::Point as DerivativePoint;
use fb_mcscf::df_cubic::K2Inputs;
use fb_mcscf::fock::Matrices;
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::orbital_pairs::Pairs;

use super::calls::{At, cubic_product, walk};
use super::cartesian::{PartTenants, expand, project};
use super::stages::{Ends, Line};
use super::{GPU0, WEIGHTS, up};
use crate::functional::Functional;
use crate::nevpt2::adjoint::sc_adjoint;
use crate::nevpt2::cubic::one_root::{self, one_root};
use crate::nevpt2::cubic_response::z_share::ZShare;
use crate::zc;

/// What [`parts`] reads: the run's, the point's and the solves'.
pub(super) struct Inputs<'a> {
    pub(super) f: &'a Functional,
    pub(super) manager: &'a EriManager,
    /// The manager's dimensions and the atoms', the basis and the aux
    /// basis, and the nuclei's charges.
    pub(super) at: (&'a EriDims, usize),
    pub(super) bases: (&'a BasisSet, &'a BasisSet),
    pub(super) charges: &'a [PointCharge],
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
    /// The pairs; z^c,A and (Z, z)^A, a coordinate's column after another.
    pub(super) pairs: &'a Pairs,
    pub(super) solved: (&'a [f64], &'a [f64]),
}

/// The tenants [`parts`] takes: the parts' own, ḣ, Ḃ and ċ and 𝔞^C already
/// in them, the spare sigma, the pinned end `io` with the Lagrangian's
/// (Z, z) at its head, and the body's layout.
pub(super) struct Tenants<'l> {
    pub(super) pt: PartTenants<'l>,
    pub(super) sigma: Sigma<'l>,
    pub(super) io: PinnedScratch<'l, f64>,
    pub(super) body: one_root::Spans,
}

/// The parts into `out` (the module's) from z^c,A and (Z, z)^A; returns
/// the product's raw asymmetry and ‖(Z, z)‖.
///
/// The stages, in order: the host stacks onto the projected Cartesians
/// ([`Stage::stacks`]), N's adjoint at the point ([`Stage::adjoint`]), and
/// the body at k = 3 zero, its total dropped ([`Stage::body`]).
///
/// # Errors
/// An upload's, a download's or a read's failure, the adjoint's,
/// [`zc::adjoint`]'s and [`one_root`]'s.
pub(super) fn parts<'l>(
    line: &Line<'_, 'l, '_>,
    i: &Inputs<'_>,
    t: Tenants<'l>,
    ends: &mut Ends<'_, '_, 'l, '_, '_>,
    out: [&mut [f64]; 8],
) -> Result<(f64, f64)> {
    let _parts = scope!(info, "parts");
    let stage = Stage {
        line,
        i,
        at: Sizes::new(i),
    };
    let Tenants {
        mut pt,
        mut sigma,
        io,
        body,
    } = t;
    let h = &mut *ends.host;
    h.multipliers.copy_from_slice(&io[..stage.at.per]);
    let z_norm = h.multipliers.iter().map(|v| v * v).sum::<f64>().sqrt();
    let _io = stage.stacks(ends, io, &mut pt.stacks)?;
    stage.adjoint(ends, &mut pt, &mut sigma)?;
    let asymmetry = stage.body(ends, &mut pt, &mut sigma, body, out)?;
    Ok((asymmetry, z_norm))
}

/// The extents [`parts`]' stages share.
#[derive(Clone, Copy)]
struct Sizes {
    /// `n_mo` and `n_act`; `n_mo²` and `n_aux n_mo²`.
    m: usize,
    a: usize,
    m2: usize,
    qm2: usize,
    /// The Cartesians, the determinants, the packed pairs and the two
    /// together.
    x: usize,
    dim: usize,
    count: usize,
    per: usize,
}

impl Sizes {
    /// The extents of `i`'s run.
    fn new(i: &Inputs<'_>) -> Self {
        let (f, (_, n_atom)) = (i.f, i.at);
        let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
        let (m2, qm2, x) = (m * m, q * m * m, 3 * n_atom);
        let dim = i.point.2.len();
        let count = i.pairs.count();
        let per = count + dim;
        Self {
            m,
            a,
            m2,
            qm2,
            x,
            dim,
            count,
            per,
        }
    }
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
        at: &Sizes,
        stacks: &'a [DeviceScratch<'_, f64>; 6],
        first: &'a [DeviceScratch<'_, f64>; 3],
        adjoint: &'a [DeviceScratch<'_, f64>; 4],
    ) -> Self {
        let Sizes {
            m2, qm2, x, dim, ..
        } = *at;
        let [h_dot, b_dot, c_dot, kappa_dev, kappa_nr_dev, zcs] = stacks;
        let [f_h, f_l, f_y] = first;
        let [h_bar, lambda, y, _] = adjoint;
        Self {
            adjoint: (part(h_bar, 0, m2), part(lambda, 0, qm2), part(y, 0, dim)),
            first: (
                part(f_h, 0, x * m2),
                part(f_l, 0, x * qm2),
                part(f_y, 0, x * dim),
            ),
            stacks: [
                part(h_dot, 0, x * m2),
                part(b_dot, 0, x * qm2),
                part(c_dot, 0, x * dim),
                part(kappa_dev, 0, x * m2),
                part(kappa_nr_dev, 0, x * m2),
            ],
            zcs: part(zcs, 0, x * m2),
        }
    }
}

/// What [`parts`]' stages read: the entry's line, the parts' inputs and
/// the extents.
struct Stage<'s, 'a, 'l, 'p> {
    line: &'s Line<'a, 'l, 'p>,
    i: &'s Inputs<'s>,
    at: Sizes,
}

impl<'l> Stage<'_, '_, 'l, '_> {
    /// The host stacks onto the projected Cartesians, Σ_i Q_ix s_i, and
    /// the CP columns Σ_y P_xy λ_y, then κ, κ_nr and z^c,C up into
    /// `stacks` and γ and Γ down through `io`, handed back.
    fn stacks(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        mut io: PinnedScratch<'l, f64>,
        stacks: &mut [DeviceScratch<'l, f64>; 6],
    ) -> Result<PinnedScratch<'l, f64>> {
        let i = self.i;
        let Sizes {
            m,
            a,
            m2,
            x,
            dim,
            count,
            per,
            ..
        } = self.at;
        let (held, h) = (&mut *ends.held, &mut *ends.host);
        let (zc, z) = i.solved;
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
        expand(rows, x, (m2, |c, l| zc[c * m2 + l]), &mut h.zc);
        expand(rows, x, (per, |c, l| z[c * per + l]), &mut h.z);
        let s = i.share;
        let shares = |c: usize, l: usize| s.joint[c * per + l] + s.frame[c * per + l];
        expand(rows, x, (count, shares), &mut h.shares);
        let (cp_o, cp_c) = i.cp;
        expand(&h.p, x, (count, |c, l| cp_o[c * count + l]), &mut h.cp_o);
        expand(&h.p, x, (dim, |c, l| cp_c[c * dim + l]), &mut h.cp_c);
        let columns = self.columns(&h.cp_o, &h.cp_c);
        for (c, column) in h.lambda.chunks_mut(per).enumerate() {
            columns.pack(c, column);
        }
        let [_, _, _, kappa_dev, kappa_nr_dev, zcs] = stacks;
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
        Ok(gamma2)
    }

    /// The CP columns over the projected Cartesians, orbital `cp_o` and
    /// CI `cp_c`.
    fn columns<'c>(&self, cp_o: &'c [f64], cp_c: &'c [f64]) -> Columns<'c> {
        let Sizes { x, dim, count, .. } = self.at;
        Columns::new((&cp_o[..x * count], &cp_c[..x * dim], &[]), (count, dim), x)
    }

    /// N's adjoint at the point into `pt`'s: E_corr's by SC's walk, then
    /// Φ's at z^c onto it.
    fn adjoint(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        pt: &mut PartTenants<'l>,
        sigma: &mut Sigma<'l>,
    ) -> Status {
        let (i, f) = (self.i, self.i.f);
        let Sizes { m2, qm2, dim, .. } = self.at;
        let (h_mo, b_mo, vector) = i.point;
        let Ends {
            held,
            end,
            work,
            pc,
            host_work,
            ..
        } = ends;
        let pc = pc.as_mut();
        let gpu = held.gpu(GPU0);
        let [h_bar, lambda, y, w_act] = &mut pt.adjoint;
        let [arrays, bars] = &mut pt.arrays;
        let mut own = part_mut(work, 0, work.len());
        sc_adjoint(
            gpu,
            f,
            (h_mo, b_mo),
            i.strings,
            (&vector, Parity::None),
            |built, energy_bars, l, host, scratch| {
                walk(gpu, f, (built, energy_bars, l), (host, scratch), pc)
            },
            (arrays, bars),
            (
                &mut part_mut(h_bar, 0, m2),
                &mut part_mut(lambda, 0, qm2),
                &mut part_mut(y, 0, dim),
            ),
            &mut *end,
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
            (&mut *end, &mut **host_work),
            &mut own,
        )?;
        Ok(())
    }

    /// The eight parts onto zeros in `out` by [`one_root`] over `pt`'s
    /// stacks, the cubic product along each line, each part then
    /// projected by P on every index; returns the product's raw
    /// asymmetry.
    fn body(
        &self,
        ends: &mut Ends<'_, '_, 'l, '_, '_>,
        pt: &mut PartTenants<'l>,
        sigma: &mut Sigma<'l>,
        body: one_root::Spans,
        mut out: [&mut [f64]; 8],
    ) -> Result<f64> {
        let (i, f) = (self.i, self.i.f);
        let Sizes { a, m2, x, per, .. } = self.at;
        let (h_mo, b_mo, vector) = i.point;
        let h = &mut *ends.host;
        let on = OnDevice::new(&self.at, &pt.stacks, &pt.first, &pt.adjoint);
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
        let columns = self.columns(&h.cp_o, &h.cp_c);
        let input = K2Inputs {
            basis: i.bases,
            charges: i.charges,
            point: &point,
            active: i.active,
            rdms: (&h.gamma, &h.gamma2),
            fit: i.fit,
            first: i.ao,
            lambda: &h.lambda[..x * per],
        };
        let (line, h_line) = (&mut pt.line, &mut pt.h_line);
        let (strings, zc_point) = (i.strings, i.zc);
        let mut pc = ends.pc.as_mut();
        let cubic = |gpu: &GpuResources,
                     (spare, w): (&mut Sigma<'_>, &mut [f64]),
                     l: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
                     g: &mut PartMut<'_, f64>|
         -> Status {
            let at = At::new(f, (h_mo, b_mo), vector, zc_point, strings);
            cubic_product(
                gpu,
                at,
                (spare, l, g),
                (&mut *h_line, w),
                (line, pc.as_deref_mut()),
            )
        };
        let mut body = body.carve(self.line.scratch);
        // The body adds onto the parts.
        out.iter_mut().for_each(|p| p.fill(0.0));
        let [p0, p1, p2, p3, p4, p5, p6, p7] = &mut out;
        let [h_dot, b_dot, c_dot, kappa_dev, kappa_nr_dev] = on.stacks;
        let stacks = (h_dot, b_dot, c_dot, kappa_dev, kappa_nr_dev);
        let (asymmetry, _, _) = one_root(
            &mut body,
            f,
            i.manager,
            (i.at.0, i.bases),
            &mut *ends.held,
            (i.build, i.fit, (i.ao, i.charges)),
            ((h_mo, b_mo, vector), (sigma, strings)),
            (on.adjoint, on.first, stacks, on.zcs),
            (&[], cubic),
            (&mut ends.end, &mut pt.h_chunk, &mut *ends.host_work),
            (
                Skeleton {
                    phi: &mut h.phi,
                    density: &mut h.density,
                    weight: &mut h.weight,
                    w: &mut h.w,
                },
                &mut h.raw,
            ),
            (
                &mut *ends.relaxed,
                (&input, &columns),
                &h.multipliers[..per],
            ),
            (&h.z, (&h.kappa_nr, &h.kappa_oo), &h.shares, i.x_n),
            (&h.zero, &h.zero),
            [p0, p1, p2, p3, p4, p5, p6, p7].map(|p| &mut **p),
            &mut h.total,
        )?;
        for part in out {
            project(part, &h.p, x, &mut h.next);
        }
        Ok(asymmetry)
    }
}
