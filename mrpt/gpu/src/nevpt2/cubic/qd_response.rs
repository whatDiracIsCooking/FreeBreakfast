//! Computes a QD state's term (i) past k = 3 along the Hessian's kept
//! tangents (`docs/nevpt2_cubic.md`, "A QD state", "The 2n+1 form").
//!
//! It is b^A, the multiplier responses z^c,A, ζ^A and (Z, {z_r}, Θ)^A and
//! the body's twelve parts at one symmetric W, by [`qd_response()`] over
//! [`Spans`]' tenants, the QD sibling of
//! [`response`](super::response::response()). SC's or PC's, by [`Spans`]'
//! `pc`.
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
//! - `stages`: [`qd_response()`]'s stages, a method each.

mod calls;
mod dynamic;
mod parts;
mod spans;
mod stages;

use contracts::debug_requires;
pub use dynamic::Dynamic;
use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::{DeviceSlice, Part};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::v_potential_en::PointCharge;
use fb_mcscf::fock::Matrices;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::rotating_pairs;
pub use spans::{Host, Spans};
use stages::{Carried, Cut, Ends, Extents, Line, Out};

use super::qd_body;
use super::response::calls::{PcEnds, coordinate_records};
use super::response::cartesian::expand;
use super::response::{project, up};
use crate::nevpt2::adjoint::Functional;
use crate::nevpt2::hessian::accumulate;
use crate::nevpt2::hessian_tangents::Degenerate;
use crate::nevpt2::pc_adjoint::HeldPool;
use crate::nevpt2::qd_hvp::QdEmptyReport;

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

/// Returns the equal pairs' rotations θ^A_sr = ⟨c_s|ċ^A_r⟩, one for each
/// equal pair r < s of `weights`, a coordinate after another, from the
/// orthonormal `roots` and the tangents' `c_dot`.
///
/// Each root's part is `dim` long: ċ^A_r = ξ^A_r + Σ_s θ^A_sr c_s with
/// ξ^A_r off every root.
///
/// ```
/// use fb_mrpt::nevpt2::cubic::qd_response::equal_rotations;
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

/// Writes the responses b^A, z^c,A and (Z, {z_r}, Θ)^A and the body's
/// twelve parts into `into` and `parts_into` at the caller's point and H̃
/// `relaxed` over it.
///
/// The point is the strings, the core energy and the active-space
/// integrals, h_MO and B_MO, the average's Fock matrices, γ and Γ, and
/// H̃'s diagonal. It runs on gpu0 under the manager's lock and every
/// GPU's, in `spans`' and `body`'s tenants of `scratch`:
///
/// 1. the coordinates' (h^A, τ^A, W^A), an atom at a time
///    ([`derivative::Tenants::integrals`](fb_mcscf::derivative::Tenants::integrals))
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
/// guard of that line's stencil. At dynamic weights they are the same: the
/// kept ċ are the response at the converged ones, and ẇ moves no ket.
///
/// # Errors
/// An enqueue's, a copy's or a read's failure, the manager calls', N's
/// adjoint's, the product's, `refuse`'s, the shares' and the solve's (a
/// degenerate inactive pair, an equal pair's roots too close or its θ^A
/// too large, a column past its tolerance), and the body's;
/// `InvalidConfig` with no coordinate. At dynamic weights `Unsupported`
/// where two converged weights agree and `Numerical` for one under the
/// floor, both before any device work, and [`qd_dynamic_solve`]'s.
///
/// [`qd_adjoint`]: crate::nevpt2::qd_adjoint::qd_adjoint()
/// [`zc::adjoint`]: crate::nevpt2::zc::adjoint()
/// [`qd_n_share`]: crate::nevpt2::cubic_response::qd_n_share::qd_n_share()
/// [`rho_share`]: crate::nevpt2::cubic_response::rho_share::rho_share()
/// [`qd_z_share`]: crate::nevpt2::cubic_response::qd_z_share::qd_z_share()
/// [`qd_pairs_share`]: crate::nevpt2::cubic_response::qd_pairs_share::qd_pairs_share()
/// [`qd_source`]: crate::nevpt2::cubic_response::qd_source::qd_source()
/// [`qd_solve`]: crate::nevpt2::cubic_response::qd_solve::qd_solve()
/// [`qd_dynamic_solve`]: crate::nevpt2::cubic_response::qd_dynamic_solve::qd_dynamic_solve()
#[expect(
    clippy::type_complexity,
    reason = "its callers are outside this file group"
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
    (into, parts_into): ((&mut [f64], &mut [f64], &mut [f64]), [&mut [f64]; 12]),
    ((host_work, host), pool, (first, refuse)): (
        (&mut [f64], &mut Host),
        &HeldPool,
        (
            impl FnOnce([&mut [f64]; 4]),
            impl FnOnce(&[QdEmptyReport]) -> Status,
        ),
    ),
) -> Result<Report> {
    let (_, rows, degenerate) = i.kept;
    let (weights, energies, _) = i.average;
    let x = 3 * i.at.1;
    if let Some(dynamic) = &i.dynamic {
        dynamic.holds(energies, weights)?;
    }
    let moving = (i.dynamic.as_ref()).map(|dynamic| (dynamic, dynamic.kept(energies, rows, x)));
    let (e, pairs) = Extents::new(i)?;
    let (strings, active, (h_mo, b_mo), fock, rdms, diagonal) = point;
    let cut = Cut::new(spans, body);
    let io = scratch.pinned(GPU0, cut.h_io);
    let end = Some(scratch.pinned(GPU0, cut.h_end));
    let work = scratch.device(GPU0, cut.work);
    let work_len = work.len();
    let records = (cut.pc).map(|_| coordinate_records(degenerate, rows, x));
    let (mut pc_info, mut h_info) = (
        scratch.device(GPU0, cut.info),
        Some(scratch.pinned(GPU0, cut.h_info)),
    );
    let pc = (cut.pc).map(|pc| PcEnds {
        pc,
        pool,
        info: &mut pc_info,
        h_info: &mut h_info,
    });
    let line = Line {
        i,
        scratch,
        strings,
        active,
        h_mo,
        b_mo,
        fock,
        rdms,
        diagonal,
        pairs,
        pool,
        moving,
        records,
        width: cut.width,
        work_len,
        e,
    };
    let mut ends = Ends {
        held,
        relaxed,
        end,
        work,
        pc,
        host_work,
        host,
    };
    let (integrals, io) = line.integrals(&mut ends, io, cut.integrals, first)?;
    let (mut adjoint, io) = line.adjoint(&mut ends, io, cut.adjoint)?;
    let (mut kept, io) = line.kept(&mut ends, io, cut.kept)?;
    let product = line.product(&mut ends, &mut adjoint, &mut kept, cut.products, refuse)?;
    let (sourced, io) =
        line.shares(&mut ends, io, &mut adjoint, &integrals, cut.shares, product)?;
    let (b, zc, z) = into;
    let out = Out { b, zc, z };
    let solved = line.solve(&mut ends, &mut adjoint, cut.block, &sourced, out)?;

    let z_norm = (ends.host.lagrangian.iter().map(|v| v * v).sum::<f64>()).sqrt();
    let carried = Carried {
        integrals,
        adjoint,
        kept,
    };
    let asymmetry = line.parts(ends, io, carried, &solved, cut.body, parts_into)?;
    let got = solved.got;
    Ok(Report {
        max_zc: got.max_zc,
        max_theta: got.theta.iter().fold(0.0, |l, v| l.max(v.abs())),
        max_zeta: got.max_zeta,
        mu: solved.mu,
        residuals: got.residuals,
        products: got.products,
        asymmetry,
        z_norm,
    })
}
