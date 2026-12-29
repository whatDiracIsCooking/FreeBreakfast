//! The one-root SC or PC cubic past k = 3 along the Hessian's kept
//! tangents (`docs/nevpt2_cubic.md`, "Steps", "The 2n+1 form"): b^A, the
//! multiplier responses z^c,A and (Z, z)^A and the eight parts, by
//! [`response`] over [`Spans`]' tenants, `nevpt2_cubic_response`'s body.
//!
//! - `calls`: the products, N's walk backwards and the degenerate-pair
//!   records, SC's or PC's.
//! - `cartesian`: the stacks taken onto the Cartesians projected onto the
//!   coordinates' span, [`project`], and the parts' [`Host`] arrays.
//! - `parts`: N's adjoint and [`one_root`] over the projected Cartesians.

pub(in crate::nevpt2::cubic) mod calls;
pub(in crate::nevpt2::cubic) mod cartesian;
mod parts;
mod spans;

use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Lease, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::v_potential_en::PointCharge;

pub use cartesian::{Host, project};
pub use spans::{Pc, Spans};

use crate::nevpt2::adjoint::Functional;
use crate::nevpt2::cubic::one_root;
use crate::nevpt2::cubic_response::n_share::{NShare, n_share};
use crate::nevpt2::cubic_response::solve::solve;
use crate::nevpt2::cubic_response::source::source;
use crate::nevpt2::cubic_response::z_share::z_share;
use crate::nevpt2::hessian::accumulate;
use crate::nevpt2::hessian_product::product_len;
use crate::nevpt2::hessian_tangents::Degenerate;
use crate::nevpt2::pc_adjoint::HeldPool;
use crate::nevpt2::sc_hvp::EmptyReport;
use calls::{At, PcEnds, coordinate_records, hessian_product};
use fb_mcscf::fock::Matrices;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::third_derivative::ThirdDerivative;
use parts::{Inputs as PartInputs, parts};

/// The GPU the body runs on.
const GPU0: usize = 0;

/// The one root's weight.
const WEIGHTS: [f64; 1] = [1.0];

/// What [`response`] reads beside the point: the run's, the Hessian's
/// kept tangents, the Lagrangian's and the CP response's.
pub struct Inputs<'a> {
    /// The caller's name, for the errors.
    pub name: &'a str,
    /// The functional at the point.
    pub f: &'a Functional,
    /// The fitted ERI manager.
    pub manager: &'a EriManager,
    /// The manager's dimensions and the atoms'.
    pub at: (&'a EriDims, usize),
    /// The core orbitals.
    pub n_core: usize,
    /// The basis and the aux basis.
    pub bases: (&'a BasisSet, &'a BasisSet),
    /// The nuclei's charges.
    pub charges: &'a [PointCharge],
    /// C and h_AO on gpu0.
    pub build: (Part<'a, f64>, Part<'a, f64>),
    /// The metric on gpu0.
    pub metric: Part<'a, f64>,
    /// The root on gpu0, the orbital energies and the solves' tolerance.
    pub root: (Part<'a, f64>, &'a [f64], f64),
    /// The Hessian's kept ḣ, Ḃ, ċ, κ and κ_nr, every coordinate's; Q's
    /// rows, `k × 3 n_atom`; its degenerate-pair records, the
    /// Cartesians'.
    pub kept: ([&'a [f64]; 5], &'a [f64], &'a [Degenerate]),
    /// The Lagrangian's z^c on the host, (Z, z) on gpu0 and X.
    #[allow(
        clippy::type_complexity,
        reason = "the Lagrangian's three reads, as it holds them"
    )]
    pub lagrangian: (&'a [f64], (Part<'a, f64>, Part<'a, f64>), &'a [f64]),
    /// The CP columns λ^x, orbital and CI apart, the Cartesians'.
    pub cp: (&'a [f64], &'a [f64]),
}

/// [`response`]'s scalars.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// The largest |z^c,A|.
    pub max_zc: f64,
    /// Each column's unreduced residual.
    pub residuals: Vec<f64>,
    /// Each column's products of H̃.
    pub products: Vec<usize>,
    /// The cubic product's raw asymmetry, max |T_ABC − T_BAC| over max
    /// |T|.
    pub asymmetry: f64,
    /// ‖(Z, z)‖, the Lagrangian's multipliers' norm.
    pub z_norm: f64,
}

/// `host` up into `dst`'s head through the pinned end `end`, handed back
/// once the copy is done.
pub(in crate::nevpt2::cubic) fn up<'l>(
    held: &mut Held<'_>,
    mut end: PinnedScratch<'l, f64>,
    host: &[f64],
    dst: &mut impl DeviceSliceMut<f64>,
) -> Result<PinnedScratch<'l, f64>> {
    end[..host.len()].copy_from_slice(host);
    let stream = held.gpu(GPU0).stream();
    Ok(turn_read!(
        stream.upload(&mut part_mut(dst, 0, host.len()), end)?
    )?)
}

/// b^A, z^c,A, (Z, z)^A and the eight parts into `into` and `parts_into`
/// at the caller's point (the strings, the core energy and the
/// active-space integrals, h_MO and B_MO, the Fock matrices, γ and Γ, and
/// H̃'s diagonal) and H̃ `relaxed` over it, on gpu0 under the manager's
/// lock and every GPU's, in `spans`' and `body`'s tenants of `scratch`:
///
/// 1. the coordinates' (h^A, τ^A, W^A), an atom at a time
///    ([`derivative::Tenants::integrals`](fb_mcscf::derivative::Tenants::integrals))
///    taken into the coordinates by [`accumulate`] at Q;
/// 2. the Hessian's first-order product along the kept t_A at the
///    Lagrangian's z^c, partner-free (SC's, or PC's at the floor over
///    `pool`), a run of coordinates at a time, each run's N share
///    ([`n_share`]), then SC's empty-perturber `reports` handed to
///    `refuse`, one a coordinate;
/// 3. Z's share at the Lagrangian's (Z, z) ([`z_share`]), the operator
///    along it, and b^A ([`source`]), E_cas's share the CP residual, zero;
/// 4. z^c,A and (Z, z)^A ([`solve`]), under PC past the Hessian's
///    degenerate-pair records, each Cartesian's taken into the
///    coordinates as Σ_x Q_ix;
/// 5. every first-order stack taken onto the Cartesians projected onto
///    the coordinates' span, P e_x with P = QᵀQ, N's adjoint at the point,
///    and the eight parts ([`one_root`]), the cubic product along each
///    line, k = 3 passed as zeros and the total dropped, each part then
///    projected by P on every index ([`project`]).
///
/// `first` fills M¹, S^x, h^x and V^x on the host, every Cartesian's, h^x
/// the core Hamiltonian's (V^x within it), before the walk. `into` is b^A (`count + n_det + n_mo²` a coordinate), z^c,A (`n_mo²`)
/// and (Z, z)^A (`count + n_det`); `host` the products', the solve's and
/// the parts' host work, `spans.host_work()` doubles, and the parts' host
/// arrays.
///
/// # Errors
/// An enqueue's, a copy's or a read's failure, the manager calls', the
/// product's, `refuse`'s, Z's share's and the solve's (a degenerate
/// inactive pair, a column past its tolerance), N's adjoint's and the
/// parts'; `InvalidConfig` with no coordinate.
#[allow(
    clippy::too_many_lines,
    reason = "the integrals, the product, Z's share, the solve and the parts, in order"
)]
#[allow(
    clippy::type_complexity,
    reason = "the point, the outputs and the caller's closures, as the step holds them"
)]
pub fn response(
    held: &mut Held<'_>,
    (scratch, spans, body): (&Lease<'_>, Spans, one_root::Spans),
    i: Inputs<'_>,
    (point, relaxed): (
        (
            (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
            (f64, &ActiveSpaceInto<'_>),
            (Part<'_, f64>, Part<'_, f64>),
            &Matrices<'_>,
            (Part<'_, f64>, Part<'_, f64>),
            &[f64],
        ),
        &mut RelaxedHessian<'_, '_>,
    ),
    (into, parts_into): ((&mut [f64], &mut [f64], &mut [f64]), [&mut [f64]; 8]),
    (host, pool, (first, refuse)): (
        (&mut [f64], &mut Host),
        &HeldPool,
        (
            impl FnOnce([&mut [f64]; 4]),
            impl FnOnce(&[EmptyReport]) -> Status,
        ),
    ),
) -> Result<Report> {
    let f = i.f;
    let ((dims, n_atom), manager) = (i.at, i.manager);
    let (n, q, a) = (dims.n_ao, dims.n_aux, f.counts.act);
    let m = n;
    let (m2, qm2, x) = (m * m, q * m * m, 3 * n_atom);
    let ([h_dot, b_dot, c_dot, kappa, kappa_nr], rows, degenerate) = i.kept;
    let k = rows.len() / x;
    let (vector, eps, tolerance) = i.root;
    let dim = vector.len();
    let pairs = Pairs::new(m, i.n_core, a)?;
    let count = pairs.count();
    let (per, len) = (count + dim, product_len(f, dim));
    let (c, h) = i.build;
    let (strings, active, point_mo, fock, rdms, diagonal) = point;
    let (b_out, zc_out, z_out) = into;
    let (host_work, host) = host;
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
        parts: part_spans,
        work,
        pc,
        info,
        h_info,
        h_first,
        h_end,
        h_io,
        ..
    } = spans;
    let dev = |span| scratch.device(GPU0, span);
    let mut io = scratch.pinned(GPU0, h_io);
    let mut end = Some(scratch.pinned(GPU0, h_end));
    let mut work = dev(work);
    let work_len = work.len();

    let records = pc.map(|_| coordinate_records(degenerate, rows, x));
    let (mut pc_info, mut h_info) = (
        scratch.device(GPU0, info),
        Some(scratch.pinned(GPU0, h_info)),
    );
    let mut ends = pc.map(|pc| PcEnds {
        pc,
        pool,
        info: &mut pc_info,
        h_info: &mut h_info,
    });

    let stage = scope!(info, "integrals");
    let [mut h_m1, mut s_x, mut h_x, mut v_x] = h_first.map(|s| scratch.pinned(GPU0, s));
    first([&mut h_m1[..], &mut s_x[..], &mut h_x[..], &mut v_x[..]]);
    let (s_x, h_x) = (&s_x[..], &h_x[..]);
    let mut m1 = dev(m1);
    let _ = turn_read!(held.gpu(GPU0).stream().upload(&mut m1, h_m1)?)?;
    let mut q_t = dev(q_t);
    io = up(held, io, rows, &mut q_t)?;
    let q_t = part(&q_t, 0, x * k);
    let [mut h_a, mut tau_a, mut w_a] = integrals.map(dev);
    let [mut h_run, mut tau_run, mut w_run] = run.map(dev);
    for (stack, l) in [(&mut h_a, m2), (&mut tau_a, m2), (&mut w_a, qm2)] {
        held.gpu(GPU0)
            .stream()
            .zero(&mut part_mut(stack, 0, k * l))?;
    }
    let mut walk = walk.carve(scratch);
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
    drop(stage);

    let mut sigma = sigma.carve(scratch, GPU0);
    let mut zc = dev(zc);
    io = up(held, io, &i.lagrangian.0[..m2], &mut zc)?;
    let at = At::new(f, point_mo, vector, part(&zc, 0, m2), strings);
    let [mut h_dev, mut b_dev, mut c_dev] = stacks.map(dev);
    for (host, into) in [
        (h_dot, &mut h_dev),
        (b_dot, &mut b_dev),
        (c_dot, &mut c_dev),
    ] {
        io = up(held, io, host, into)?;
    }
    let mut pt = part_spans.carve(scratch);
    let directions = [(&h_dev, m2), (&b_dev, qm2), (&c_dev, dim)].map(|(d, l)| part(d, 0, k * l));
    io = pt.start(held, (rows, &mut *host), io, (directions, [m2, qm2, dim]))?;

    let stage = scope!(info, "product");
    let mut products = dev(products);
    #[allow(
        clippy::disallowed_methods,
        reason = "the reports and N's share, the library's host vectors, a run after another"
    )]
    let (reports, n_share_all) = {
        let mut reports = Vec::new();
        let mut n: Option<NShare> = None;
        for start in (0..k).step_by(width) {
            let w = width.min(k - start);
            let directions = (
                part(&h_dev, start * m2, w * m2),
                part(&b_dev, start * qm2, w * qm2),
                part(&c_dev, start * dim, w * dim),
            );
            let got = hessian_product(
                held.gpu(GPU0),
                at,
                &mut sigma,
                directions,
                &mut part_mut(&mut products, 0, w * len),
                (&mut end, &mut *host_work),
                (&mut part_mut(&mut work, 0, work_len), ends.as_mut()),
            )?;
            reports.extend(got);
            let run = part(&products, 0, w * len);
            pt.first_order(held.gpu(GPU0), (start, w), (run, [m2, qm2, dim]))?;
            let share = n_share(
                held.gpu(GPU0),
                f,
                part(&products, 0, w * len),
                dim,
                &mut end,
            )?;
            match n.as_mut() {
                Some(n) => {
                    n.rows.extend(share.rows);
                    n.koo.extend(share.koo);
                }
                None => n = Some(share),
            }
        }
        (
            reports,
            n.ok_or_else(|| Error::config(format!("{}: no coordinates", i.name)))?,
        )
    };
    refuse(&reports)?;
    drop(stage);

    let stage = scope!(info, "z share");
    let (z_o, z_c) = i.lagrangian.1;
    let mut lambda = dev(lambda);
    let stream = held.gpu(GPU0).stream();
    stream.copy_device(&mut part_mut(&mut lambda, 0, count), &part(&z_o, 0, count))?;
    stream.copy_device(&mut part_mut(&mut lambda, count, dim), &part(&z_c, 0, dim))?;
    let multipliers = turn_read!(stream.download(io, &part(&lambda, 0, per))?)?;
    let mut op = op.carve(scratch);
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
        (&mut third, &mut *relaxed),
        (&mut sigma, strings),
        (m, i.n_core, a),
        (vector, (&multipliers[..count], &multipliers[count..per])),
        (
            &part(&h_a, 0, k * m2),
            &part(&tau_a, 0, k * m2),
            &part(&w_a, 0, k * qm2),
        ),
        (kappa, c_dot),
        &mut part_mut(&mut work, 0, work_len),
        &mut end,
    )?;
    let b = source(n_share_all, &share);
    drop(stage);

    let solve_stage = scope!(info, "solve");
    let mut block = block.carve(scratch);
    let got = solve(
        held,
        (&mut block, &mut *relaxed),
        (diagonal, tolerance),
        f,
        (&b, eps, records.as_deref()),
        (point_mo, vector),
        (&mut sigma, strings),
        (&mut end, &mut *host_work),
        &mut part_mut(&mut work, 0, work_len),
    )?;
    for c in 0..k {
        let column = &mut b_out[c * (per + m2)..(c + 1) * (per + m2)];
        column[..per].copy_from_slice(&b.rows[c * per..(c + 1) * per]);
        column[per..].copy_from_slice(&b.koo[c * m2..(c + 1) * m2]);
        let z = &mut z_out[c * per..(c + 1) * per];
        z[..count].copy_from_slice(&got.orbital[c * count..(c + 1) * count]);
        z[count..].copy_from_slice(&got.ci[c * dim..(c + 1) * dim]);
    }
    zc_out.copy_from_slice(&got.zc[..k * m2]);
    drop(solve_stage);

    let inputs = PartInputs {
        f,
        manager,
        at: i.at,
        bases: i.bases,
        charges: i.charges,
        build: (c, h),
        fit: (i.metric, part(&m1, 0, 3 * q * q)),
        ao: (s_x, h_x),
        point: (point_mo.0, point_mo.1, vector),
        zc: part(&zc, 0, m2),
        strings,
        active,
        fock,
        rdms,
        rows,
        kappa: (kappa, kappa_nr),
        share: &share,
        x_n: i.lagrangian.2,
        cp: (&i.cp.0[..x * count], &i.cp.1[..x * dim]),
        pairs: &pairs,
    };
    let (asymmetry, z_norm) = parts(
        &inputs,
        held,
        (&mut pt, body, scratch),
        (relaxed, &mut sigma),
        (&mut end, multipliers, &mut work),
        ((&*zc_out, &*z_out), parts_into, (host, host_work)),
        ends.as_mut(),
    )?;
    Ok(Report {
        max_zc: got.max_zc,
        residuals: got.residuals,
        products: got.products,
        asymmetry,
        z_norm,
    })
}
