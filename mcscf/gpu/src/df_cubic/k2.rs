//! `casscf_cubic_response`'s group k = 2 (`docs/casscf_cubic.md`, "A
//! state average's root", "Steps"): `Σ_(xy|z) e^xy[𝔡^z]`, each coordinate
//! z of a run the caller chooses [`cubic::k2`]'s E_xy at a run of values,
//!
//! | Value | Density | Weights | F^\[x\] stacks |
//! |---|---|---|---|
//! | ∂_λ 𝔡_I·λ^z | [`FirstOrder::rotation`] at K = λ^z's pairs on root I's RDMs, the transition RDMs of λ^z's CI part and Θ at root I's one-hot weights | (1, 1) | along K by [`derivative::Tenants::fock_rotated`], at the transition by [`sa_terms::Tenants::z_c`], both at root I's point |
//! | 𝔡_{z^z}, a state average's | [`FirstOrder::rotation`] at K = z^z's pairs on the average's RDMs, the transition of z^z's CI part and Θ at the average's weights | (1, 1) | as the first, at the average's point |
//! | 𝔡_I ∘ τ^z, τ^z = −½ S^z | [`FirstOrder::transformed`] on root I's RDMs | (1, 0) | none: explicit-only |
//!
//! then [`cubic::k2::split`] into the group's `(3 n_atom)³` accumulator.
//! State-specific, the run is the first and third values. The second value
//! is the moved term `2⟨F[I^(xy)], τ^z⟩` of eq. exyz, which counts here,
//! not in k = 3 (the page's decisions). F^\[x\] along λ^z is recomputed a
//! coordinate at a time, one more walk a z: the Hessian's stacks keep
//! F^\[x\] at the base only.
//!
//! **At a nonzero z**, a state average's run adds ∂_λ 𝔡_z·λ^z and
//! 𝔡_z ∘ τ^z, the values of [`cubic::densities`]' second-order table at
//! K_λ = λ^z's pairs and K_z = z's, ḡ the average's RDMs, T̄_λ and T̄_z the
//! transitions of λ^z's and z's CI rows and Θ at the average's weights:
//!
//! | Value | Orbitals | Weights | F^\[x\] stacks |
//! |---|---|---|---|
//! | each point k of [`STENCIL`] | C (1 + s_k K_λ) | (0, connection's / h) | along K_z at ḡ by `fock_rotated` at C (1 + s_k K_λ), at T̄_z by [`sa_terms::Tenants::transition`] there, the active space formed there |
//! | each point k, the explicit side | C (1 + s_k (K_λ + τ^z)) | (explicit's / h, 0) | none |
//! | the CI side, K_z on ḡ + T̄_λ with ½ g_st | C | (1, 1) | along K_z at ḡ + T̄_λ, and `transition` at [`densities::ci_rows`](crate::cubic::densities::ci_rows)' vectors |
//! | the generators' product on ḡ with ½ g_st | C | (1, 1) | along it at ḡ, and the CI side's |
//!
//! [`k2_z`] runs a state average's values alone, 𝔡_{z^z} and the
//! second-order ones, at a caller's z and z^x: no root I's first two.
//!
//! The explicit side is both parts' explicit pass at once, each linear in
//! its generator along s; τ^z stays off the connection terms. `fock_rotated`
//! reads of its point the orbitals and the RDMs alone, so each displaced
//! point is the average's with those two replaced. The step h is 0.02
//! over `‖K_λ‖ + ‖τ^z‖` (Frobenius), so that `s_k` times the generators
//! is at most 0.08: the stencil is exact on the explicit
//! pass's quartic and the connection's degree eight, and a higher degree
//! left by the displaced orbitals is under `576 (h ‖K‖)⁸` of a value.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::v_potential_en::PointCharge;
use fb_recipes::congruence;

use crate::cubic::densities::{FirstOrder, STENCIL};
use crate::cubic::k2::Weighted;
use crate::cubic::{self};
use crate::derivative::{self, Point};
use crate::orbital_pairs::Pairs;
use crate::sa_terms::{self, Transition};
use crate::third_derivative::Rotations;
use crate::{OP_N, OP_T, exy, hessian_explicit, home};

mod second;
mod spans;

use second::{Coordinate, Passes, at_weights, direction, fock_along, rotate, second_order};
use spans::Shape;
pub use spans::{K2Spans, K2Tenants};

/// The GPU everything past the manager's passes runs on.
const GPU0: usize = 0;
/// The one root's weight: the state-specific cubic.
const ROOT: [f64; 1] = [1.0];
/// The ring the active space at a displaced C is sized at: the deeper of
/// the two a manager takes, as `derivative`'s τ pass.
const RING: usize = 2;
/// The second-order stencil's largest step times its generators (the
/// module's), over [`STENCIL`]'s largest offset 4.
const STEP: f64 = 0.02;
/// The displaced orbital sets a coordinate holds: [`STENCIL`]'s points,
/// then its explicit side's (the points of nonzero explicit weight).
const MOVED: usize = 12;
/// The F^\[x\] stacks of the second-order values a coordinate: the CI
/// side's along K_z, the product's along it, g_st's, then each point's
/// along K_z and at T̄_z.
const STACKS: usize = 3 + 2 * STENCIL.len();

/// Returns the `(device, pinned)` bytes of the ERI buffer that the manager
/// calls of [`k2`] need at the least, at `(n_mo, n_core, n_act)` orbitals
/// over `n_gpus` GPUs.
///
/// They are the derivative walk's ([`derivative::least`]), z_c's
/// ([`sa_terms::least`]), the connection's ([`exy::least`]), the rotated
/// explicit pass's ([`hessian_explicit::rotated_least`]) and the active
/// space at a displaced C ([`EriManager::active_space_least`]). What the
/// `eri` step makes the buffer at for a plan that calls it.
///
/// ```
/// use fb_integrals::df_eri::EriDims;
/// use fb_mcscf::df_cubic::k2_least;
///
/// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
/// let place = |stamp: fb_basis::BasisStamp| {
///     stamp.primitive_normalized().place(&molecule).unwrap()
/// };
/// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
/// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
/// let dims = EriDims::count(&basis, Some(&aux));
/// let least = k2_least(&dims, &aux, (14, 1, 4), 1);
/// assert!(least.0 >= fb_mcscf::exy::least(&dims, 14).0);
/// ```
#[must_use]
pub fn k2_least(
    dims: &EriDims,
    aux: &BasisSet,
    orbitals: (usize, usize, usize),
    n_gpus: usize,
) -> (usize, usize) {
    [
        derivative::least(dims, aux, orbitals),
        sa_terms::least(dims, aux, orbitals.0),
        exy::least(dims, orbitals.0),
        hessian_explicit::rotated_least(dims, aux, orbitals, n_gpus),
        EriManager::active_space_least(dims, (orbitals.0, orbitals.2), RING),
    ]
    .into_iter()
    .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)))
}

/// What [`k2`] and [`k2_averaged`] read: the method's inputs, root I's
/// point and the Hessian's CP columns.
pub struct K2Inputs<'a> {
    /// The orbital basis and the aux basis, the manager's.
    pub basis: (&'a BasisSet, &'a BasisSet),
    /// The nuclei's charges.
    pub charges: &'a [PointCharge],
    /// Root I's point on gpu0: every root, at I's one-hot weights.
    pub point: &'a Point<'a>,
    /// The core energy and the active-space integrals at the point.
    pub active: (f64, &'a ActiveSpaceInto<'a>),
    /// Root I's γ (`n_act²`) and Γ (`n_act⁴`) on the host, the
    /// densities' base.
    pub rdms: (&'a [f64], &'a [f64]),
    /// The metric `(P|Q)` and M¹ on gpu0, `n_aux²` and `3 n_aux²`.
    pub fit: (Part<'a, f64>, Part<'a, f64>),
    /// Every coordinate's AO S^x, then h^x = T^x + V^x, `3 n_atom n_ao²`
    /// each on the host.
    pub first: (&'a [f64], &'a [f64]),
    /// λ^x, the Hessian's CP columns in the operator's layout at the
    /// average's weights (the packed pairs, every root's CI rows, then Θ at
    /// the rotating pairs, or at every pair on
    /// [`K2Spans::with_every_rotation`]'s layout), one column a coordinate.
    pub lambda: &'a [f64],
}

/// What [`k2_averaged`] reads beside [`K2Inputs`]: a state average's
/// terms, every column in [`K2Inputs::lambda`]'s layout.
#[derive(Clone, Copy)]
pub struct K2Average<'a> {
    /// The average's point on gpu0, at its weights.
    pub point: &'a Point<'a>,
    /// The average's γ̄ (`n_act²`) and Γ̄ (`n_act⁴`) on the host.
    pub rdms: (&'a [f64], &'a [f64]),
    /// The gradient's multiplier z, one column.
    pub z: &'a [f64],
    /// z^x, one column a coordinate.
    pub zx: &'a [f64],
}

/// Adds the group k = 2 (the module's) of the coordinates `run` into `into`,
/// the `(3 n_atom)³` accumulator at `(x 3 n_atom + y) 3 n_atom + z`.
///
/// Runs that cover every coordinate once give the group. On gpu0 under the
/// manager's lock and every GPU's, `sigma` and `sets` the roots' CI tables.
/// The manager is made at a least holding [`k2_least`]. The spans are
/// [`K2Spans::new`]'s.
///
/// # Errors
/// The passes' (`Unsupported` for a basis past the derivative kernels,
/// before anything is launched), an enqueue's and a read's.
///
/// # Panics
/// As the passes'. If an earlier read through the tenants failed, which
/// took its host end with it.
#[debug_requires(
    eq!(tenants.shape.n, dims.n_ao)
        && eq!(tenants.shape.q, dims.n_aux)
        && eq!(tenants.shape.atoms, input.basis.0.natoms() as usize),
    "the spans were laid out for this manager and molecule"
)]
#[debug_requires(
    eq!(input.point.weights.len(), tenants.shape.roots)
        && eq!(input.rdms.0.len(), tenants.shape.a.pow(2))
        && eq!(input.rdms.1.len(), tenants.shape.a.pow(4)),
    "the point is over the spans' roots, γ n_act² and Γ n_act⁴"
)]
#[debug_requires(
    eq!(input.first.0.len(), 3 * tenants.shape.atoms * dims.n_ao * dims.n_ao)
        && eq!(input.first.1.len(), input.first.0.len()),
    "S^x and h^x are every coordinate's AO blocks"
)]
#[debug_requires(
    eq!(input.lambda.len(), 3 * tenants.shape.atoms * tenants.shape.size)
        && le!(run.end, 3 * tenants.shape.atoms)
        && eq!(into.len(), (3 * tenants.shape.atoms).pow(3)),
    "λ^x is a column a coordinate, the run within them and the accumulator (3 n_atom)³"
)]
#[debug_requires(
    fits_i32!(dims.n_ao.checked_mul(tenants.shape.m)),
    "n_ao n_mo is a 32-bit extent"
)]
#[track_caller]
#[debug_requires(tenants.average.is_none(), "the spans are state-specific")]
pub fn k2(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (tenants, sigma, sets): (
        &mut K2Tenants<'_>,
        &mut Sigma<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    input: &K2Inputs<'_>,
    run: Range<usize>,
    into: &mut [f64],
) -> Status {
    body(
        manager,
        dims,
        held,
        (tenants, sigma, sets),
        input,
        (None, true, false),
        run,
        into,
    )
}

/// [`k2`] at root I of a state average, with its 𝔡_{z^z} at `average`'s
/// z^x and, at a nonzero z, its second-order values (the module's), the
/// spans [`K2Spans::averaged`]'s.
///
/// # Errors
/// The passes' (`Unsupported` for a basis past the derivative kernels,
/// before anything is launched), an enqueue's and a read's.
///
/// # Panics
/// As [`k2`]'s.
#[debug_requires(
    eq!(tenants.shape.n, dims.n_ao)
        && eq!(tenants.shape.q, dims.n_aux)
        && eq!(tenants.shape.atoms, input.basis.0.natoms() as usize),
    "the spans were laid out for this manager and molecule"
)]
#[debug_requires(
    eq!(input.point.weights.len(), tenants.shape.roots)
        && eq!(input.rdms.0.len(), tenants.shape.a.pow(2))
        && eq!(input.rdms.1.len(), tenants.shape.a.pow(4)),
    "the point is over the spans' roots, γ n_act² and Γ n_act⁴"
)]
#[debug_requires(
    eq!(input.first.0.len(), 3 * tenants.shape.atoms * dims.n_ao * dims.n_ao)
        && eq!(input.first.1.len(), input.first.0.len()),
    "S^x and h^x are every coordinate's AO blocks"
)]
#[debug_requires(
    eq!(input.lambda.len(), 3 * tenants.shape.atoms * tenants.shape.size)
        && le!(run.end, 3 * tenants.shape.atoms)
        && eq!(into.len(), (3 * tenants.shape.atoms).pow(3)),
    "λ^x is a column a coordinate, the run within them and the accumulator (3 n_atom)³"
)]
#[debug_requires(
    fits_i32!(dims.n_ao.checked_mul(tenants.shape.m)),
    "n_ao n_mo is a 32-bit extent"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the manager, the guards, the tenants and the CI, the inputs, the run and the accumulator"
)]
#[track_caller]
#[debug_requires(tenants.average.is_some(), "the spans are averaged")]
#[debug_requires(
    eq!(average.point.weights.len(), tenants.shape.roots)
        && eq!(average.rdms.0.len(), tenants.shape.a.pow(2))
        && eq!(average.rdms.1.len(), tenants.shape.a.pow(4))
        && eq!(average.z.len(), tenants.shape.size)
        && eq!(average.zx.len(), input.lambda.len()),
    "the average's point over the spans' roots, its RDMs, z a column and z^x λ^x's"
)]
pub fn k2_averaged(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (tenants, sigma, sets): (
        &mut K2Tenants<'_>,
        &mut Sigma<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    input: &K2Inputs<'_>,
    average: &K2Average<'_>,
    run: Range<usize>,
    into: &mut [f64],
) -> Status {
    body(
        manager,
        dims,
        held,
        (tenants, sigma, sets),
        input,
        (Some(*average), true, false),
        run,
        into,
    )
}

/// Computes the z terms of [`k2_averaged`] alone, at the caller's z and z^x
/// over [`K2Spans::averaged`]'s spans at any number of roots, one root of
/// weight 1 included.
///
/// They are the values 𝔡_{z^z} (`G^xy·z^z`) and, at a nonzero z, the
/// second-order ones (`(A^xy z)·λ^z` with z's connection share 𝔡_z ∘ τ^z),
/// no root I's ∂_λ 𝔡_I·λ^z or 𝔡_I ∘ τ^z. An all-zero z or coordinate's z^z
/// adds nothing and runs no pass, so a caller takes z's terms and z^x's
/// apart.
///
/// # Errors
/// As [`k2_averaged`]'s.
///
/// # Panics
/// As [`k2`]'s.
#[debug_requires(
    eq!(tenants.shape.n, dims.n_ao)
        && eq!(tenants.shape.q, dims.n_aux)
        && eq!(tenants.shape.atoms, input.basis.0.natoms() as usize),
    "the spans were laid out for this manager and molecule"
)]
#[debug_requires(
    eq!(input.point.weights.len(), tenants.shape.roots)
        && eq!(input.rdms.0.len(), tenants.shape.a.pow(2))
        && eq!(input.rdms.1.len(), tenants.shape.a.pow(4)),
    "the point is over the spans' roots, γ n_act² and Γ n_act⁴"
)]
#[debug_requires(
    eq!(input.first.0.len(), 3 * tenants.shape.atoms * dims.n_ao * dims.n_ao)
        && eq!(input.first.1.len(), input.first.0.len()),
    "S^x and h^x are every coordinate's AO blocks"
)]
#[debug_requires(
    eq!(input.lambda.len(), 3 * tenants.shape.atoms * tenants.shape.size)
        && le!(run.end, 3 * tenants.shape.atoms)
        && eq!(into.len(), (3 * tenants.shape.atoms).pow(3)),
    "λ^x is a column a coordinate, the run within them and the accumulator (3 n_atom)³"
)]
#[debug_requires(
    fits_i32!(dims.n_ao.checked_mul(tenants.shape.m)),
    "n_ao n_mo is a 32-bit extent"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the manager, the guards, the tenants and the CI, the inputs, the run and the accumulator"
)]
#[track_caller]
#[debug_requires(tenants.average.is_some(), "the spans are averaged")]
#[debug_requires(
    eq!(average.point.weights.len(), tenants.shape.roots)
        && eq!(average.rdms.0.len(), tenants.shape.a.pow(2))
        && eq!(average.rdms.1.len(), tenants.shape.a.pow(4))
        && eq!(average.z.len(), tenants.shape.size)
        && eq!(average.zx.len(), input.lambda.len()),
    "the average's point over the spans' roots, its RDMs, z a column and z^x λ^x's"
)]
pub fn k2_z(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (tenants, sigma, sets): (
        &mut K2Tenants<'_>,
        &mut Sigma<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    input: &K2Inputs<'_>,
    average: &K2Average<'_>,
    run: Range<usize>,
    into: &mut [f64],
) -> Status {
    body(
        manager,
        dims,
        held,
        (tenants, sigma, sets),
        input,
        (Some(*average), false, false),
        run,
        into,
    )
}

/// Computes the second-order stencil of [`k2_z`] alone at the magnitudes of
/// its weights, |w_k| / h, each coordinate's block in magnitude.
///
/// It is Σ_k |w_k / h| |V_k| elementwise to O(h), the stencil's summands,
/// which cancel to [`k2_z`]'s share at about h⁻¹ times it. A caller's
/// rounding bound on [`k2_z`] reads it (`docs/nevpt2_cubic.md`, "The bars");
/// at a zero z there is no stencil and it adds nothing.
///
/// # Errors
/// As [`k2_averaged`]'s.
///
/// # Panics
/// As [`k2`]'s.
#[debug_requires(
    eq!(tenants.shape.n, dims.n_ao)
        && eq!(tenants.shape.q, dims.n_aux)
        && eq!(tenants.shape.atoms, input.basis.0.natoms() as usize),
    "the spans were laid out for this manager and molecule"
)]
#[debug_requires(
    eq!(input.point.weights.len(), tenants.shape.roots)
        && eq!(input.rdms.0.len(), tenants.shape.a.pow(2))
        && eq!(input.rdms.1.len(), tenants.shape.a.pow(4)),
    "the point is over the spans' roots, γ n_act² and Γ n_act⁴"
)]
#[debug_requires(
    eq!(input.first.0.len(), 3 * tenants.shape.atoms * dims.n_ao * dims.n_ao)
        && eq!(input.first.1.len(), input.first.0.len()),
    "S^x and h^x are every coordinate's AO blocks"
)]
#[debug_requires(
    eq!(input.lambda.len(), 3 * tenants.shape.atoms * tenants.shape.size)
        && le!(run.end, 3 * tenants.shape.atoms)
        && eq!(into.len(), (3 * tenants.shape.atoms).pow(3)),
    "λ^x is a column a coordinate, the run within them and the accumulator (3 n_atom)³"
)]
#[debug_requires(
    fits_i32!(dims.n_ao.checked_mul(tenants.shape.m)),
    "n_ao n_mo is a 32-bit extent"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the manager, the guards, the tenants and the CI, the inputs, the run and the accumulator"
)]
#[track_caller]
#[debug_requires(tenants.average.is_some(), "the spans are averaged")]
#[debug_requires(
    eq!(average.point.weights.len(), tenants.shape.roots)
        && eq!(average.rdms.0.len(), tenants.shape.a.pow(2))
        && eq!(average.rdms.1.len(), tenants.shape.a.pow(4))
        && eq!(average.z.len(), tenants.shape.size)
        && eq!(average.zx.len(), input.lambda.len()),
    "the average's point over the spans' roots, its RDMs, z a column and z^x λ^x's"
)]
pub fn k2_z_magnitude(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (tenants, sigma, sets): (
        &mut K2Tenants<'_>,
        &mut Sigma<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    input: &K2Inputs<'_>,
    average: &K2Average<'_>,
    run: Range<usize>,
    into: &mut [f64],
) -> Status {
    body(
        manager,
        dims,
        held,
        (tenants, sigma, sets),
        input,
        (Some(*average), false, true),
        run,
        into,
    )
}

/// [`k2`]'s, [`k2_averaged`]'s, [`k2_z`]'s and [`k2_z_magnitude`]'s body,
/// `average` the latter three's, root I's own values with `own`, the
/// stencil's magnitudes alone with `magnitude`.
#[expect(
    clippy::too_many_arguments,
    reason = "the manager, the guards, the tenants and the CI, the inputs, the run and the accumulator"
)]
#[expect(
    clippy::too_many_lines,
    reason = "a coordinate's values, then the group's pass"
)]
#[track_caller]
fn body(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (tenants, sigma, sets): (
        &mut K2Tenants<'_>,
        &mut Sigma<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    input: &K2Inputs<'_>,
    (average, own, magnitude): (Option<K2Average<'_>>, bool, bool),
    run: Range<usize>,
    into: &mut [f64],
) -> Status {
    let K2Inputs {
        basis: bases,
        charges,
        point,
        active,
        rdms,
        fit,
        first: (s_x, h_x),
        lambda,
    } = *input;
    let tenants_shape = tenants.shape;
    let Shape {
        n,
        m,
        nc,
        a,
        count,
        dim,
        roots,
        size,
        atoms,
        most,
        rotations,
        ..
    } = tenants_shape;
    let K2Tenants {
        explicit,
        walk,
        connection,
        group,
        terms,
        packed,
        kappa,
        overlap,
        half,
        tau,
        h_io,
        h_gamma,
        h_gamma2,
        h_fock_t,
        h_fock_k,
        h_store,
        h_partner,
        h_exy,
        h_column,
        average: averaged,
        ..
    } = tenants;
    let (n2, m2) = (n * n, m * m);
    let pairs = Pairs::new(m, nc, a)?;
    let layout = average.map_or(point.weights, |average| average.point.weights);
    let head = count + dim * roots;
    let (nm, lr, r2) = (n * m, dim * roots, roots * roots);
    // z's part of the second-order values, the same at every coordinate:
    // the roots, z's direction, c ± ½ A_z c, and K_z.
    let second = match (average, averaged.as_mut()) {
        (Some(average), Some(at)) if average.z.iter().any(|&v| v != 0.0) => {
            let gpu = held.gpu(GPU0);
            let ci = home(&mut at.h_ci, "roots' read");
            let mut ci = turn_read!(gpu.stream().download(ci, &average.point.roots)?)?;
            {
                let (c, rest) = ci.split_at_mut(lr);
                let (_, rest) = rest.split_at_mut(lr + r2);
                let (d_z, rest) = rest.split_at_mut(lr);
                let (theta_z, rest) = rest.split_at_mut(r2);
                let (plus, rest) = rest.split_at_mut(lr);
                direction(&average.z[count..], c, layout, rotations, d_z, theta_z);
                plus.copy_from_slice(d_z);
                rotate(c, theta_z, plus);
                let minus = &mut rest[..lr];
                for ((p, q), c) in plus.iter_mut().zip(minus.iter_mut()).zip(&*c) {
                    (*p, *q) = (c + 0.5 * *p, c - 0.5 * *p);
                }
            }
            let mut io = home(h_io, "copies'");
            io[..count].copy_from_slice(&average.z[..count]);
            io = turn_read!(
                gpu.stream()
                    .upload(&mut part_mut(&mut *packed, 0, count), io)?
            )?;
            *h_io = Some(io);
            pairs.unpack(gpu, &*packed, &mut at.kappa_z)?;
            at.h_ci = Some(ci);
            true
        }
        _ => false,
    };
    for z in run {
        let column = &lambda[z * size..(z + 1) * size];
        if own {
            // λ^z at root I's one-hot layout: Θ at the pairs holding I, zero
            // where the average's layout has none, and the rest dropped.
            h_column[..head].copy_from_slice(&column[..head]);
            let mut from = column[head..].iter();
            let mut to = h_column[head..].iter_mut();
            for (kept, one_hot) in rotations
                .pairs(layout)
                .zip(Rotations::Unequal.pairs(point.weights))
            {
                let theta = if kept { from.next().copied() } else { None };
                if one_hot && let Some(slot) = to.next() {
                    *slot = theta.unwrap_or(0.0);
                }
            }
            // λ^z's transition at root I and F^[x]_T at it.
            terms.z_c(
                manager,
                (dims, bases),
                held,
                (&mut *walk, &mut *sigma, sets),
                (s_x, h_x),
                fit.1,
                point,
                active,
                &h_column[..],
                Transition {
                    gamma: &mut h_gamma[..],
                    gamma2: &mut h_gamma2[..],
                    fock: &mut h_fock_t[..],
                },
            )?;
        }
        // K = λ^z's pairs unpacked, and S^z up.
        let mut io = home(h_io, "copies'");
        io[..count].copy_from_slice(&column[..count]);
        io = turn_read!(
            held.gpu(GPU0)
                .stream()
                .upload(&mut part_mut(&mut *packed, 0, count), io)?
        )?;
        pairs.unpack(held.gpu(GPU0), &*packed, &mut *kappa)?;
        io[..n2].copy_from_slice(&s_x[z * n2..(z + 1) * n2]);
        io = turn_read!(
            held.gpu(GPU0)
                .stream()
                .upload(&mut part_mut(&mut *overlap, 0, n2), io)?
        )?;
        *h_io = Some(io);
        // τ^z = −½ Cᵀ S^z C.
        congruence(
            held.gpu(GPU0),
            (m, n, n, m),
            (OP_T, &point.c),
            &part(&*overlap, 0, n2),
            (OP_N, &point.c),
            (-0.5, 0.0),
            &mut part_mut(&mut *half, 0, n * m),
            &mut part_mut(&mut *tau, 0, m2),
        )?;
        // F^[x] along K, a run of atoms at a time.
        let kappa_z = part(&*kappa, 0, m2);
        if own {
            fock_along(
                &mut Passes {
                    manager,
                    dims,
                    bases,
                    held: &mut *held,
                    walk: &mut *walk,
                    sigma: &mut *sigma,
                    sets,
                    s_x,
                    h_x,
                    m1: fit.1,
                },
                atoms,
                most,
                point,
                kappa_z,
                &mut h_fock_k[..],
            )?;
        }
        // 𝔡_{z^z}: z^z's transition at the average and F^[x] at it and
        // along z^z's K, at the average's point; without the root's own
        // term, none at a zero z^z.
        let first = average.filter(|average| {
            own || average.zx[z * size..(z + 1) * size]
                .iter()
                .any(|&v| v != 0.0)
        });
        if let (Some(average), Some(at)) = (first, averaged.as_mut()) {
            let column = &average.zx[z * size..(z + 1) * size];
            at.terms.z_c(
                manager,
                (dims, bases),
                held,
                (&mut *walk, &mut *sigma, sets),
                (s_x, h_x),
                fit.1,
                average.point,
                active,
                &at_weights(column, head, layout, rotations),
                Transition {
                    gamma: &mut at.h_gamma[..],
                    gamma2: &mut at.h_gamma2[..],
                    fock: &mut at.h_fock_t[..],
                },
            )?;
            let mut io = home(h_io, "copies'");
            io[..count].copy_from_slice(&column[..count]);
            io = turn_read!(
                held.gpu(GPU0)
                    .stream()
                    .upload(&mut part_mut(&mut *packed, 0, count), io)?
            )?;
            *h_io = Some(io);
            pairs.unpack(held.gpu(GPU0), &*packed, &mut at.kappa)?;
            fock_along(
                &mut Passes {
                    manager,
                    dims,
                    bases,
                    held: &mut *held,
                    walk: &mut *walk,
                    sigma: &mut *sigma,
                    sets,
                    s_x,
                    h_x,
                    m1: fit.1,
                },
                atoms,
                most,
                average.point,
                part(&at.kappa, 0, m2),
                &mut at.h_fock_k[..],
            )?;
        }
        // The second-order values' F^[x] stacks, RDMs and orbitals.
        let mut h = 0.0;
        if second && let (Some(average), Some(at)) = (average, averaged.as_mut()) {
            let mut io = home(h_io, "τ's read");
            io = turn_read!(held.gpu(GPU0).stream().download(io, &part(&*tau, 0, m2))?)?;
            let norm = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>().sqrt();
            let scale = std::f64::consts::SQRT_2 * norm(&column[..count]) + norm(&io[..m2]);
            *h_io = Some(io);
            h = if scale > 0.0 { STEP / scale } else { 0.0 };
            second_order(
                &mut Passes {
                    manager,
                    dims,
                    bases,
                    held: &mut *held,
                    walk: &mut *walk,
                    sigma: &mut *sigma,
                    sets,
                    s_x,
                    h_x,
                    m1: fit.1,
                },
                tenants_shape,
                at,
                input,
                &average,
                &Coordinate {
                    column,
                    kappa_lambda: kappa_z,
                    tau: part(&*tau, 0, m2),
                    h,
                },
            )?;
        }
        let rotation = Weighted {
            density: FirstOrder::rotation(point.c, kappa_z, rdms, (&h_gamma[..], &h_gamma2[..])),
            fock: (&h_fock_k[..], &h_fock_t[..]),
            weights: (1.0, 1.0),
        };
        let moved = Weighted {
            density: FirstOrder::transformed(point.c, part(&*tau, 0, m2), rdms),
            fock: (&[], &[]),
            weights: (1.0, 0.0),
        };
        let mut values = [moved; 5 + MOVED];
        values[0] = rotation;
        let mut len = if own { 2 } else { 0 };
        let mut stencil = None;
        if let (Some(average), Some(at)) = (average, averaged.as_ref()) {
            if first.is_some() {
                values[len] = Weighted {
                    density: FirstOrder::rotation(
                        average.point.c,
                        part(&at.kappa, 0, m2),
                        average.rdms,
                        (&at.h_gamma[..], &at.h_gamma2[..]),
                    ),
                    fock: (&at.h_fock_k[..], &at.h_fock_t[..]),
                    weights: (1.0, 1.0),
                };
                len += 1;
            }
            if second {
                let ga = a * a + a.pow(4);
                let rdm = |k: usize| {
                    (
                        &at.h_rdms[k * ga..][..a * a],
                        &at.h_rdms[k * ga + a * a..][..ga - a * a],
                    )
                };
                let stack = |k: usize| &at.h_stacks[k * 3 * atoms * m2..][..3 * atoms * m2];
                let base = at.h_base.as_ref().expect("the CI side's base is home");
                let (t_z, half) = (rdm(0), rdm(2));
                let c = average.point.c;
                let k_z = part(&at.kappa_z, 0, m2);
                values[len] = Weighted {
                    density: FirstOrder::rotation(c, k_z, (&base[..a * a], &base[a * a..ga]), half),
                    fock: (stack(0), stack(2)),
                    weights: (1.0, 1.0),
                };
                values[len + 1] = Weighted {
                    density: FirstOrder::rotation(c, part(&at.product, 0, m2), average.rdms, half),
                    fock: (stack(1), stack(2)),
                    weights: (1.0, 1.0),
                };
                len += 2;
                stencil = Some(len);
                if h > 0.0 {
                    let mut side = STENCIL.len();
                    for (k, &(_, we, wc)) in STENCIL.iter().enumerate() {
                        let (we, wc) = match magnitude {
                            true => (we.abs(), wc.abs()),
                            false => (we, wc),
                        };
                        let at_k = |j: usize| part(&at.moved, j * nm, nm);
                        values[len] = Weighted {
                            density: FirstOrder::rotation(at_k(k), k_z, average.rdms, t_z),
                            fock: (stack(3 + k), stack(3 + STENCIL.len() + k)),
                            weights: (0.0, wc / h),
                        };
                        len += 1;
                        if we != 0.0 {
                            values[len] = Weighted {
                                density: FirstOrder::rotation(at_k(side), k_z, average.rdms, t_z),
                                fock: (&[], &[]),
                                weights: (we / h, 0.0),
                            };
                            side += 1;
                            len += 1;
                        }
                    }
                }
            }
        }
        let start = if magnitude { stencil.unwrap_or(len) } else { 0 };
        if len == start {
            continue;
        }
        group.build(
            manager,
            (dims, bases),
            held,
            (&mut *explicit, &mut *connection),
            (point.h, s_x, charges),
            fit,
            (&mut h_store[..], &mut h_partner[..]),
            &values[start..len],
            &mut h_exy[..],
        )?;
        if magnitude {
            h_exy.iter_mut().for_each(|v| *v = v.abs());
        }
        cubic::k2::split(z, h_exy, into);
    }
    Ok(())
}
