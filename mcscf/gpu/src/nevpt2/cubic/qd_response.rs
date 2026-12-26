//! A QD state's term (i) past k = 3 along the Hessian's kept tangents
//! (`docs/nevpt2_cubic.md`, "A QD state", "The 2n+1 form"): b^A, the
//! multiplier responses z^c,A, ζ^A and (Z, {z_r}, Θ)^A and the body's
//! twelve parts at one symmetric W, by [`qd_response()`] over [`Spans`]'
//! tenants, the QD sibling of [`response`](super::response::response()).
//! SC's or PC's, by [`Spans`]' `pc`.
//!
//! **A pair of roots** r < s, s inner, is either of two kinds by
//! [`rotating_pairs`]. A rotating one has a multiplier Θ_sr and a CP
//! column's Θ^x_sr; an equal one has a multiplier ζ_sr, and its rotation
//! θ^A_sr (`docs/nevpt2_hessian.md`, Eq. `qd-theta`) is read off the kept
//! tangents, ⟨c_s|ċ^A_r⟩ ([`equal_rotations`]). Weights with pairs of both
//! kinds take each at its own.
//!
//! - `calls`: the calls SC and PC answer each by their own.
//! - `parts`: [`qd_body`](super::qd_body::qd_body()) over the projected
//!   Cartesians.
//! - `dynamic`: what dynamic weights add.
//! - `spans`: the tenants and the [`Host`] arrays.

mod calls;
mod dynamic;
mod parts;
mod spans;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::v_potential_en::PointCharge;

pub use dynamic::Dynamic;
pub use spans::{Host, Spans};

use super::qd_body;
use super::response::calls::{PcEnds, coordinate_records};
use super::response::cartesian::expand;
use super::response::{project, up};
use crate::fock::Matrices;
use crate::nevpt2::adjoint::Functional;
use crate::nevpt2::cubic_response::qd_dynamic_solve::qd_dynamic_solve;
use crate::nevpt2::cubic_response::qd_n_share::{QdNShare, qd_n_share};
use crate::nevpt2::cubic_response::qd_pairs_share::qd_pairs_share;
use crate::nevpt2::cubic_response::qd_solve::qd_solve;
use crate::nevpt2::cubic_response::qd_source::qd_source;
use crate::nevpt2::cubic_response::qd_z_share::qd_z_share;
use crate::nevpt2::cubic_response::rho_share::rho_share;
use crate::nevpt2::hessian::accumulate;
use crate::nevpt2::hessian_product::product_len;
use crate::nevpt2::hessian_tangents::Degenerate;
use crate::nevpt2::pc_adjoint::HeldPool;
use crate::nevpt2::qd_adjoint::qd_adjoint;
use crate::nevpt2::qd_hvp::QdEmptyReport;
use crate::nevpt2::zc;
use crate::orbital_pairs::Pairs;
use crate::relaxed_hessian::RelaxedHessian;
use crate::third_derivative::{Rotations, ThirdDerivative};
use crate::zvector::rotating_pairs;
use calls::{At, qd_hessian_product, walk as walk_back};
use parts::{Inputs as PartInputs, Tenants as PartTenants, parts};

/// The GPU the body runs on.
const GPU0: usize = 0;

/// What [`qd_response()`] reads beside the point: the run's, the Hessian's
/// kept tangents, the state's Lagrangian and the CP response's.
pub struct Inputs<'a> {
    /// The caller's name, for the errors.
    pub name: &'a str,
    /// The functional at the point, all-electron.
    pub f: &'a Functional,
    /// The fitted ERI manager.
    pub manager: &'a EriManager,
    /// The manager's dimensions and the atoms'.
    pub at: (&'a EriDims, usize),
    /// The basis and the aux basis.
    pub bases: (&'a BasisSet, &'a BasisSet),
    /// The nuclei's charges.
    pub charges: &'a [PointCharge],
    /// C and h_AO on gpu0.
    pub build: (Part<'a, f64>, Part<'a, f64>),
    /// The metric on gpu0.
    pub metric: Part<'a, f64>,
    /// The state average: its weights, its roots' energies, and the roots
    /// side by side on gpu0.
    pub average: (&'a [f64], &'a [f64], Part<'a, f64>),
    /// The orbital energies and the solves' tolerance.
    pub solve: (&'a [f64], f64),
    /// The Hessian's kept ḣ, Ḃ, every root's raw ċ, κ and κ_nr, every
    /// coordinate's; Q's orthonormal rows, `k × 3 n_atom`; and its
    /// degenerate-pair records, the Cartesians'. SC reads none.
    pub kept: ([&'a [f64]; 5], &'a [f64], &'a [Degenerate]),
    /// The symmetric W, `n_roots²`: W^P = R_P R_Pᵀ of the state P.
    pub w: &'a [f64],
    /// At dynamic weights, their function and the roots' scalars; none at
    /// fixed ones.
    pub dynamic: Option<Dynamic<'a>>,
    /// The state's Lagrangian.
    pub lagrangian: Lagrangian<'a>,
    /// The CP columns λ^x, orbital, every root's CI and Θ at the rotating
    /// pairs, the Cartesians', a column after another.
    pub cp: (&'a [f64], &'a [f64], &'a [f64]),
}

/// A QD state's Lagrangian at W, as [`qd_response()`] reads it.
pub struct Lagrangian<'a> {
    /// z^c on the host, `n_mo²`.
    pub zc: &'a [f64],
    /// Z over the packed pairs and every root's z_r, on gpu0.
    pub z: (Part<'a, f64>, Part<'a, f64>),
    /// Θ_sr on the host, every pair r < s, s inner, not read at an equal
    /// one.
    pub theta: &'a [f64],
    /// ζ_sr on the host in the same layout, zero at a rotating pair.
    pub zeta: &'a [f64],
    /// X of N's adjoint, `n_mo²`.
    pub x: &'a [f64],
}

/// [`qd_response()`]'s scalars.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// The largest |z^c,A|.
    pub max_zc: f64,
    /// The largest |Θ^A|, 0 where no pair rotates.
    pub max_theta: f64,
    /// The largest |ζ^A|, 0 where every pair rotates.
    pub max_zeta: f64,
    /// μ^A at dynamic weights, a root a coordinate; empty at fixed ones.
    pub mu: Vec<f64>,
    /// Each column's unreduced residual, then at dynamic weights Y's
    /// (eq. dw3), a root each.
    pub residuals: Vec<f64>,
    /// Each coordinate's column's products of H̃.
    pub products: Vec<usize>,
    /// The cubic product's raw asymmetry, max |T_ABC − T_BAC| over max
    /// |T|.
    pub asymmetry: f64,
    /// ‖(Z, {z_r}, Θ)‖, the Lagrangian's multipliers' norm.
    pub z_norm: f64,
}

/// θ^A_sr = ⟨c_s|ċ^A_r⟩ at each equal pair r < s of `weights`, a coordinate
/// after another, from the orthonormal `roots` and the tangents' `c_dot`,
/// each root's part `dim` long: ċ^A_r = ξ^A_r + Σ_s θ^A_sr c_s with ξ^A_r
/// off every root.
///
/// ```
/// use fb_mcscf::nevpt2::cubic::qd_response::equal_rotations;
///
/// // Two roots of three determinants turned by 0.25, ξ_0 past them.
/// let roots = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
/// let c_dot = [0.0, 0.25, 0.5, -0.25, 0.0, 0.0];
/// assert_eq!(equal_rotations(&[0.5, 0.5], (&roots, 3), &c_dot), [0.25]);
/// assert!(equal_rotations(&[0.6, 0.4], (&roots, 3), &c_dot).is_empty());
/// ```
#[debug_requires(
    eq!(roots.len(), weights.len() * dim) && eq!(c_dot.len() % roots.len(), 0),
    "a root a weight, and c_dot every root's a coordinate"
)]
#[must_use]
#[allow(
    clippy::disallowed_methods,
    reason = "a number an equal pair and coordinate"
)]
pub fn equal_rotations(weights: &[f64], (roots, dim): (&[f64], usize), c_dot: &[f64]) -> Vec<f64> {
    let r = weights.len();
    c_dot
        .chunks_exact(roots.len())
        .flat_map(|column| {
            (0..r)
                .flat_map(move |low| (low + 1..r).map(move |high| (low, high)))
                .zip(rotating_pairs(weights))
                .filter(|(_, rotates)| !rotates)
                .map(move |((low, high), _)| {
                    (roots[high * dim..(high + 1) * dim].iter())
                        .zip(&column[low * dim..(low + 1) * dim])
                        .map(|(c, d)| c * d)
                        .sum()
                })
        })
        .collect()
}

/// b^A, z^c,A, (Z, {z_r}, Θ)^A and the body's twelve parts into `into` and
/// `parts_into` at the caller's point (the strings, the core energy and
/// the active-space integrals, h_MO and B_MO, the average's Fock matrices,
/// γ and Γ, and H̃'s diagonal) and H̃ `relaxed` over it, on gpu0 under the
/// manager's lock and every GPU's, in `spans`' and `body`'s tenants of
/// `scratch`:
///
/// 1. the coordinates' (h^A, τ^A, W^A), an atom at a time
///    ([`derivative::Tenants::integrals`](crate::derivative::Tenants::integrals))
///    taken into the coordinates by [`accumulate`] at Q;
/// 2. N's adjoint at the point: E^corr\[W\]'s by [`qd_adjoint`], then
///    Φ^SA's at z^c onto it ([`zc::adjoint`]);
/// 3. the QD product along the kept t_A at W and z^c, partner-free, a run
///    of coordinates at a time, each run's N share ([`qd_n_share`]) and
///    𝔞^C, then SC's empty-perturber reports handed to `refuse`, one a
///    coordinate, under PC none;
/// 4. E_ρ's share at ρ = diag W ([`rho_share`]), Z's ([`qd_z_share`]) and
///    the pairs' at p_sr = 2 (w_r − w_s) Θ_sr + ζ_sr ([`qd_pairs_share`]), and
///    b^A ([`qd_source`]);
/// 5. z^c,A, ζ^A and (Z, {z_r}, Θ)^A ([`qd_solve`]), under PC past the
///    degenerate-pair records, taken into the coordinates;
/// 6. every first-order stack taken onto the Cartesians projected onto the
///    coordinates' span, P e_x with P = QᵀQ, each root's RDMs and Fock
///    matrices, and the twelve parts
///    ([`qd_body`](super::qd_body::qd_body())), k = 3 absent and the total
///    dropped, each part then projected by P on every index ([`project`]).
///
/// At dynamic weights ([`Inputs::dynamic`]) the same six with ẇ^A in stage
/// 3's directions, stage 4's E_ρ share at the mix with the weights' own
/// ([`qd_weight_share`](crate::nevpt2::cubic_response::qd_weight_share::qd_weight_share())),
/// stage 5's [`qd_dynamic_solve`], μ^A with it, and stage 6's
/// [`qd_dynamic::body`](super::qd_dynamic::body()), whose parts' order
/// `parts_into` is then.
///
/// `first` fills M¹, S^x, h^x and V^x on the host, every Cartesian's, h^x
/// the core Hamiltonian's (V^x within it), before the walk. `into` is, a
/// coordinate, b^A (its rows, the packed pairs, every root's and the pairs
/// r < s, then its κ_oo rows, `n_mo²`), z^c,A (`n_mo²`) and (Z, {z_r},
/// Θ)^A (b^A's rows' layout, an equal pair's row its ζ^A); `parts_into` is
/// [`qd_body`](super::qd_body::qd_body())'s order; `host` is
/// [`Spans::host_work`] doubles and the [`Host`] arrays, and `pool` holds
/// [`qd_sc_hessian_product_pool`](crate::nevpt2::hessian_product::qd_sc_hessian_product_pool)'s
/// slabs, under PC
/// [`qd_pc_cubic_product_pool`](crate::nevpt2::cubic_product::qd_pc_cubic_product_pool)'s,
/// the product's of stage 3 among them.
///
/// Under PC a product's lifts refuse a block where a ket's null modes lift
/// onto another state: stage 3's along the generator u, as the Hessian's
/// step has already refused them, and stage 6's along each raw line, a
/// guard of that line's stencil.
///
/// # Errors
/// An enqueue's, a copy's or a read's failure, the manager calls', N's
/// adjoint's, the product's, `refuse`'s, the shares' and the solve's (a
/// degenerate inactive pair, an equal pair's roots too close or its θ^A
/// too large, a column past its tolerance), and the body's;
/// `InvalidConfig` with no coordinate. At dynamic weights `Unsupported`
/// where two converged weights agree and `Numerical` for one under the
/// floor, both before any device work, and [`qd_dynamic_solve`]'s.
#[allow(
    clippy::too_many_lines,
    reason = "the integrals, the adjoint, the product, the shares, the solve and the parts, in order"
)]
#[allow(
    clippy::type_complexity,
    reason = "the point, the outputs and the caller's closures, as the step holds them"
)]
pub fn qd_response(
    held: &mut Held<'_>,
    (scratch, spans, body): (&Lease<'_>, Spans, qd_body::Spans),
    i: &Inputs<'_>,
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
    (into, mut parts_into): ((&mut [f64], &mut [f64], &mut [f64]), [&mut [f64]; 12]),
    ((host_work, host), pool, (first, refuse)): (
        (&mut [f64], &mut Host),
        &HeldPool,
        (
            impl FnOnce([&mut [f64]; 4]),
            impl FnOnce(&[QdEmptyReport]) -> Status,
        ),
    ),
) -> Result<Report> {
    let f = i.f;
    let ((dims, n_atom), manager) = (i.at, i.manager);
    let (n, q, a, nc) = (dims.n_ao, dims.n_aux, f.counts.act, f.counts.core);
    let m = f.n_mo();
    let (m2, qm2, x) = (m * m, q * m * m, 3 * n_atom);
    let ([h_dot, b_dot, c_dot, kappa, kappa_nr], rows, degenerate) = i.kept;
    let k = rows.len() / x;
    let (weights, energies, vectors) = i.average;
    let (eps, tolerance) = i.solve;
    if let Some(dynamic) = &i.dynamic {
        if spans.pc.is_some() {
            return Err(Error::unsupported(format!(
                "{}: a dynamically weighted PC-QD state's cubic",
                i.name
            )));
        }
        dynamic.holds(energies, weights)?;
    }
    let moving = (i.dynamic.as_ref()).map(|dynamic| (dynamic, dynamic.kept(energies, rows, x)));
    let (r, ny) = (weights.len(), vectors.len());
    let dim = ny / r;
    let pairs = Pairs::new(m, nc, a)?;
    let (count, n_pairs) = (pairs.count(), r * (r - 1) / 2);
    let (cas, per, len) = (count + ny, count + ny + n_pairs, product_len(f, ny));
    let (c, h) = i.build;
    let (strings, active, (h_mo, b_mo), fock, rdms, diagonal) = point;
    let (b_out, zc_out, z_out) = into;
    let Spans {
        width,
        sigma,
        m1,
        q_t,
        q: to_cartesian,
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
        first: first_spans,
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
        (held.gpu(GPU0).stream()).zero(&mut part_mut(stack, 0, k * l))?;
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
        for (chunk, l, stack) in [
            (&h_run, m2, &mut h_a),
            (&tau_run, m2, &mut tau_a),
            (&w_run, qm2, &mut w_a),
        ] {
            accumulate(
                held.gpu(GPU0),
                (q_t, x),
                (3 * atom, 3),
                (part(chunk, 0, 3 * l), l),
                &mut part_mut(stack, 0, k * l),
            )?;
        }
    }
    drop(stage);

    let stage = scope!(info, "adjoint");
    let mut sigma = sigma.carve(scratch, GPU0);
    let mut zc_dev = dev(zc);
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
    let mut adjoint = adjoint.map(dev);
    let mut arrays = arrays.map(dev);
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
                walk_back(gpu, f, (built, i.w), bars, (host, scratch), ends.as_mut())
            },
            (builders, bars),
            (
                &mut part_mut(h_bar, 0, m2),
                &mut part_mut(bar, 0, qm2),
                &mut part_mut(y, 0, ny),
            ),
            &mut back,
            &mut part_mut(&mut work, 0, work_len),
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
            (&mut back, &mut *host_work),
            &mut part_mut(&mut work, 0, work_len),
        )?;
        io = turn_read!(gpu.stream().download(io, &part(y, 0, ny))?)?;
        host.y.copy_from_slice(&io[..ny]);
    }
    end = back;
    drop(stage);

    let [mut h_dev, mut b_dev, mut c_dev] = kept.map(dev);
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
    let mut to_cartesian = dev(to_cartesian);
    io = up(held, io, &host.q[..k * x], &mut to_cartesian)?;
    let to_cartesian = part(&to_cartesian, 0, k * x);
    let mut stacks = stacks.map(dev);
    let mut first_order = first_spans.map(dev);
    let gpu = held.gpu(GPU0);
    for ((stack, from), l) in stacks[..3]
        .iter_mut()
        .zip([&h_dev, &b_dev, &c_dev])
        .zip([m2, qm2, ny])
    {
        let onto = &mut part_mut(stack, 0, x * l);
        gpu.stream().zero(onto)?;
        accumulate(
            gpu,
            (to_cartesian, k),
            (0, k),
            (part(from, 0, k * l), l),
            onto,
        )?;
    }
    for (stack, l) in first_order.iter_mut().zip([m2, qm2, ny]) {
        gpu.stream().zero(&mut part_mut(stack, 0, x * l))?;
    }

    let stage = scope!(info, "product");
    let at = At {
        f,
        integrals: (h_mo, b_mo),
        average: (weights, vectors),
        wz: (i.w, z_c),
        strings,
    };
    let mut products = dev(products);
    #[allow(
        clippy::disallowed_methods,
        reason = "the reports, the library's host vectors, a run after another"
    )]
    let mut reports: Vec<QdEmptyReport> = Vec::new();
    let mut n_share: Option<QdNShare> = None;
    let mut omega = Vec::new();
    for start in (0..k).step_by(width) {
        let w = width.min(k - start);
        let gpu = held.gpu(GPU0);
        let got = qd_hessian_product(
            gpu,
            at,
            &mut sigma,
            (
                part(&h_dev, start * m2, w * m2),
                part(&b_dev, start * qm2, w * qm2),
                part(&c_dev, start * ny, w * ny),
                (moving.as_ref()).map(|(_, kept)| &kept.slot[start * r..(start + w) * r]),
            ),
            &mut part_mut(&mut products, 0, w * (len + ny)),
            (&mut end, &mut *host_work, pool),
            (&mut part_mut(&mut work, 0, work_len), ends.as_mut()),
        )?;
        #[allow(clippy::disallowed_methods, reason = "a run's reports and ṗ")]
        {
            reports.extend(got.0);
            omega.extend(got.1);
        }
        // 𝔞^C's ẏ is the raw one, past the products.
        let fields = [(0, m2), (w * m2, qm2), (w * len, ny)];
        for (stack, (at, l)) in first_order.iter_mut().zip(fields) {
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
            &mut end,
        )?;
        match n_share.as_mut() {
            #[allow(clippy::disallowed_methods, reason = "a run's share onto the others'")]
            Some(all) => {
                all.rows.extend(share.rows);
                all.koo.extend(share.koo);
            }
            None => n_share = Some(share),
        }
    }
    let n_share = n_share.ok_or_else(|| Error::config(format!("{}: no coordinates", i.name)))?;
    refuse(&reports)?;
    drop(stage);

    let stage = scope!(info, "shares");
    let (z_o, z_r) = i.lagrangian.z;
    let mut lambda = dev(lambda);
    let stream = held.gpu(GPU0).stream();
    stream.zero(&mut part_mut(&mut lambda, 0, per))?;
    stream.copy_device(&mut part_mut(&mut lambda, 0, count), &part(&z_o, 0, count))?;
    stream.copy_device(&mut part_mut(&mut lambda, count, ny), &part(&z_r, 0, ny))?;
    io = turn_read!(stream.download(io, &part(&lambda, 0, cas))?)?;
    host.lagrangian[..cas].copy_from_slice(&io[..cas]);
    let rotates = || rotating_pairs(weights);
    host.lagrangian[cas..].fill(0.0);
    let held_theta = (i.lagrangian.theta.iter().zip(rotates())).filter(|(_, rotates)| *rotates);
    for (to, (theta, _)) in host.lagrangian[cas..].iter_mut().zip(held_theta) {
        *to = *theta;
    }
    let mut op = op.carve(scratch);
    let mut third = ThirdDerivative::with_rotations(
        manager,
        (dims, i.bases.0),
        held,
        (c, h),
        strings,
        (vectors, weights),
        part(&lambda, 0, per),
        &mut op,
        Rotations::Every,
    )?;
    let z_share = qd_z_share(
        held,
        (&mut third, &mut *relaxed),
        (&mut sigma, strings),
        (m, nc, a),
        (
            vectors,
            (&host.lagrangian[..count], &host.lagrangian[count..cas]),
        ),
        (
            &part(&h_a, 0, k * m2),
            &part(&tau_a, 0, k * m2),
            &part(&w_a, 0, k * qm2),
        ),
        (kappa, c_dot),
        &mut part_mut(&mut work, 0, work_len),
        &mut end,
    )?;
    #[allow(clippy::disallowed_methods, reason = "a number a root and a pair")]
    let (rho, p): (Vec<f64>, Vec<f64>) = (
        (0..r).map(|s| i.w[s * r + s]).collect(),
        (0..r)
            .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
            .zip(i.lagrangian.theta.iter().zip(i.lagrangian.zeta))
            .zip(rotates())
            .map(|(((low, high), (theta, zeta)), rotates)| match rotates {
                true => 2.0 * (weights[low] - weights[high]) * theta,
                false => *zeta,
            })
            .collect(),
    );
    let rho = match &moving {
        None => rho_share(
            held.gpu(GPU0),
            f,
            (&host.h_mo[..m2], &host.b_mo[..qm2]),
            ((&host.roots[..ny], dim), &rho),
            (h_dot, b_dot, c_dot),
            (&mut sigma, strings),
            (&mut part_mut(&mut work, 0, work_len), &mut host.b_line),
            &mut end,
        )?,
        Some((dynamic, kept)) => dynamic.shares(
            held.gpu(GPU0),
            f,
            (energies, &rho, kept),
            (rows, x),
            (h_dot, b_dot, c_dot),
            &mut omega,
            (&mut sigma, strings),
            &mut part_mut(&mut work, 0, work_len),
            &mut end,
            host,
        )?,
    };
    let (at_point, at_roots) = (
        (&host.h_mo[..m2], &host.b_mo[..qm2]),
        (&host.roots[..ny], dim),
    );
    let turned = qd_pairs_share(
        held.gpu(GPU0),
        f,
        at_point,
        (at_roots, &p),
        (h_dot, b_dot, c_dot),
        (&mut sigma, strings),
        (&mut part_mut(&mut work, 0, work_len), &mut host.b_line),
        &mut end,
    )?;
    // The CASSCF side's orbital rows: b^A's past N's share.
    for coordinate in 0..k {
        let at = coordinate * per;
        for l in 0..count {
            let joint = z_share.joint[at + l] + z_share.frame[at + l];
            host.kappa[coordinate * count + l] = rho.rows[at + l] + joint + turned.rows[at + l];
        }
    }
    let sources = &host.kappa;
    expand(
        rows,
        x,
        (count, |c, l| sources[c * count + l]),
        &mut host.shares,
    );
    let b = qd_source(n_share, &rho, &z_share, &turned);
    drop(stage);

    let stage = scope!(info, "solve");
    let turned = equal_rotations(weights, at_roots, c_dot);
    let mut block = block.carve(scratch);
    let mut mu = Vec::new();
    let got = match &i.dynamic {
        None => qd_solve(
            held,
            (&mut block, &mut *relaxed),
            (diagonal, tolerance),
            f,
            ((&b.rows, &b.koo), eps, records.as_deref()),
            (energies, &turned),
            ((h_mo, b_mo), at_point, vectors),
            (&mut sigma, strings),
            (&mut end, &mut *host_work),
            &mut part_mut(&mut work, 0, work_len),
        )?,
        Some(dynamic) => {
            let got = qd_dynamic_solve(
                held,
                (&mut block, &mut *relaxed),
                (diagonal, tolerance),
                f,
                ((&b.rows, &b.koo, &omega), eps, records.as_deref()),
                (energies, dynamic.gradients, Some(dynamic.weights)),
                ((h_mo, b_mo), at_point, vectors),
                (&mut sigma, strings),
                (&mut end, &mut *host_work),
                &mut part_mut(&mut work, 0, work_len),
            )?;
            mu = got.mu;
            let mut responses = got.responses;
            #[allow(clippy::disallowed_methods, reason = "a number a root")]
            responses.residuals.extend(got.residuals);
            responses
        }
    };
    for c in 0..k {
        let column = &mut b_out[c * (per + m2)..(c + 1) * (per + m2)];
        column[..per].copy_from_slice(&b.rows[c * per..(c + 1) * per]);
        column[per..].copy_from_slice(&b.koo[c * m2..(c + 1) * m2]);
        let z = &mut z_out[c * per..(c + 1) * per];
        z[..count].copy_from_slice(&got.orbital[c * count..(c + 1) * count]);
        z[count..cas].copy_from_slice(&got.ci[c * ny..(c + 1) * ny]);
        for (values, kind) in [(&got.theta, true), (&got.zeta, false)] {
            let own = &values[c * (values.len() / k)..];
            let places = (z[cas..].iter_mut().zip(rotates())).filter(|(_, r)| *r == kind);
            places.zip(own).for_each(|((to, _), v)| *to = *v);
        }
    }
    zc_out.copy_from_slice(&got.zc[..k * m2]);
    drop(stage);

    let z_norm = (host.lagrangian.iter().map(|v| v * v).sum::<f64>()).sqrt();
    let asymmetry = parts(
        held,
        (i, &pairs),
        &PartInputs {
            fit: (i.metric, part(&m1, 0, 3 * q * q)),
            first: (s_x, h_x),
            point: (h_mo, b_mo, vectors),
            zc: z_c,
            strings,
            active,
            fock,
            rdms,
            kappa: (kappa, kappa_nr),
            solved: (&*zc_out, &*z_out),
            turned: &turned,
            mu: &mu,
        },
        (
            PartTenants {
                stacks,
                first: first_order,
                adjoint,
                roots,
                line: dev(line),
                h_line: Some(scratch.pinned(GPU0, h_line)),
                h_chunk: Some(scratch.pinned(GPU0, h_chunk)),
                work,
            },
            body,
            scratch,
        ),
        (relaxed, &mut sigma),
        (io, &mut end, host_work),
        ends.as_mut(),
        parts_into.each_mut().map(|p| &mut **p),
        host,
    )?;
    for part in parts_into {
        project(part, &host.p, x, &mut host.next);
    }
    Ok(Report {
        max_zc: got.max_zc,
        max_theta: got.theta.iter().fold(0.0, |l, v| l.max(v.abs())),
        max_zeta: got.max_zeta,
        mu,
        residuals: got.residuals,
        products: got.products,
        asymmetry,
        z_norm,
    })
}
