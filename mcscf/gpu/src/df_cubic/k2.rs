//! `casscf_cubic_response`'s group k = 2 (`docs/casscf_cubic.md`, "A
//! state average's root", "Steps"): `Σ_(xy|z) e^xy[𝔡^z]`, each coordinate
//! z of a run the caller chooses [`cubic::k2`](crate::cubic::k2)'s E_xy at a run of values,
//!
//! | Value | Density | Weights | F^\[x\] stacks |
//! |---|---|---|---|
//! | ∂_λ 𝔡_I·λ^z | [`FirstOrder::rotation`](crate::cubic::densities::FirstOrder::rotation) at K = λ^z's pairs on root I's RDMs, the transition RDMs of λ^z's CI part and Θ at root I's one-hot weights | (1, 1) | along K by [`derivative::Tenants::fock_rotated`], at the transition by [`sa_terms::Tenants::z_c`], both at root I's point |
//! | 𝔡_{z^z}, a state average's | [`FirstOrder::rotation`](crate::cubic::densities::FirstOrder::rotation) at K = z^z's pairs on the average's RDMs, the transition of z^z's CI part and Θ at the average's weights | (1, 1) | as the first, at the average's point |
//! | 𝔡_I ∘ τ^z, τ^z = −½ S^z | [`FirstOrder::transformed`](crate::cubic::densities::FirstOrder::transformed) on root I's RDMs | (1, 0) | none: explicit-only |
//!
//! then [`cubic::k2::split`](crate::cubic::k2::split) into the group's `(3 n_atom)³` accumulator.
//! State-specific, the run is the first and third values. The second value
//! is the moved term `2⟨F[I^(xy)], τ^z⟩` of eq. exyz, which counts here,
//! not in k = 3 (the page's decisions). F^\[x\] along λ^z is recomputed a
//! coordinate at a time, one more walk a z: the Hessian's stacks keep
//! F^\[x\] at the base only.
//!
//! **At a nonzero z**, a state average's run adds ∂_λ 𝔡_z·λ^z and
//! 𝔡_z ∘ τ^z, the values of [`cubic::densities`](crate::cubic::densities)' second-order table at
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
use fb_core_gpu::device::{Part, part};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::v_potential_en::PointCharge;

use crate::cubic::densities::STENCIL;
use crate::derivative::{self, Point};
use crate::orbital_pairs::Pairs;
use crate::{exy, hessian_explicit, sa_terms};

mod second;
mod spans;
mod stages;

use second::{Passes, fock_along};
use spans::Shape;
pub use spans::{K2Spans, K2Tenants};
use stages::{
    Filled, Fixed, GroupPass, Parts, average_transition, connection_generator, generator,
    group_pass, own_transition, second_arrays, values, z_part,
};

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
        Entry {
            manager,
            dims,
            held,
            tenants,
            sigma,
            sets,
            input,
        },
        &Terms {
            average: None,
            own: true,
            magnitude: false,
        },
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
        Entry {
            manager,
            dims,
            held,
            tenants,
            sigma,
            sets,
            input,
        },
        &Terms {
            average: Some(*average),
            own: true,
            magnitude: false,
        },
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
        Entry {
            manager,
            dims,
            held,
            tenants,
            sigma,
            sets,
            input,
        },
        &Terms {
            average: Some(*average),
            own: false,
            magnitude: false,
        },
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
        Entry {
            manager,
            dims,
            held,
            tenants,
            sigma,
            sets,
            input,
        },
        &Terms {
            average: Some(*average),
            own: false,
            magnitude: true,
        },
        run,
        into,
    )
}

/// What the four entries hand [`body`]: the manager and its guards, the
/// tenants, the CI tables and the inputs.
struct Entry<'p, 'h, 't, 's, 'd, 'i> {
    manager: &'p EriManager,
    dims: &'p EriDims,
    held: &'p mut Held<'h>,
    tenants: &'p mut K2Tenants<'t>,
    sigma: &'p mut Sigma<'s>,
    sets: (&'p DeviceStringSet<'d>, &'p DeviceStringSet<'d>),
    input: &'p K2Inputs<'i>,
}

/// Which values [`body`] runs: `average` [`k2_averaged`]'s, [`k2_z`]'s and
/// [`k2_z_magnitude`]'s, root I's own values with `own`, the stencil's
/// magnitudes alone with `magnitude`.
struct Terms<'a> {
    average: Option<K2Average<'a>>,
    own: bool,
    magnitude: bool,
}

/// [`k2`]'s, [`k2_averaged`]'s, [`k2_z`]'s and [`k2_z_magnitude`]'s body:
/// z's part once, then each coordinate's stages in order and the group's
/// pass over its values.
#[track_caller]
fn body(
    entry: Entry<'_, '_, '_, '_, '_, '_>,
    terms: &Terms<'_>,
    run: Range<usize>,
    into: &mut [f64],
) -> Status {
    let Entry {
        manager,
        dims,
        held,
        tenants,
        sigma,
        sets,
        input,
    } = entry;
    let shape = tenants.shape;
    let K2Tenants {
        explicit,
        walk,
        connection,
        group,
        terms: z_c,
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
    let fixed = Fixed {
        shape,
        pairs: Pairs::new(shape.m, shape.nc, shape.a)?,
        layout: terms
            .average
            .map_or(input.point.weights, |average| average.point.weights),
        input,
        average: terms.average,
        own: terms.own,
        magnitude: terms.magnitude,
    };
    let mut passes = Passes {
        manager,
        dims,
        bases: input.basis,
        held,
        walk,
        sigma,
        sets,
        s_x: input.first.0,
        h_x: input.first.1,
        m1: input.fit.1,
    };
    let mut filled = Filled {
        terms: z_c,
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
        h_column,
        averaged: averaged.as_mut(),
    };
    let mut pass = GroupPass {
        group,
        explicit,
        connection,
        h_store,
        h_partner,
        h_exy,
    };
    let second = z_part(&mut *passes.held, &fixed, &mut filled)?;
    for z in run {
        coordinate(&mut passes, &fixed, &mut filled, &mut pass, second, z, into)?;
    }
    Ok(())
}

/// Coordinate `z`'s stages in order and the group's pass over its values
/// into `into`, the second-order values with `second`.
#[track_caller]
fn coordinate(
    passes: &mut Passes<'_, '_, '_, '_, '_>,
    fixed: &Fixed<'_>,
    filled: &mut Filled<'_, '_>,
    pass: &mut GroupPass<'_, '_>,
    second: bool,
    z: usize,
    into: &mut [f64],
) -> Status {
    let Shape {
        m,
        size,
        atoms,
        most,
        ..
    } = fixed.shape;
    let column = &fixed.input.lambda[z * size..(z + 1) * size];
    if fixed.own {
        own_transition(passes, fixed, filled, column)?;
    }
    generator(&mut *passes.held, fixed, filled, z, column)?;
    connection_generator(&mut *passes.held, fixed, filled)?;
    // F^[x] along K, a run of atoms at a time.
    if fixed.own {
        fock_along(
            passes,
            atoms,
            most,
            fixed.input.point,
            part(&*filled.kappa, 0, m * m),
            &mut filled.h_fock_k[..],
        )?;
    }
    // 𝔡_{z^z}: without the root's own term, none at a zero z^z.
    let first = fixed.average.filter(|average| {
        fixed.own
            || average.zx[z * size..(z + 1) * size]
                .iter()
                .any(|&v| v != 0.0)
    });
    if let Some(average) = first {
        let column = &average.zx[z * size..(z + 1) * size];
        average_transition(passes, fixed, filled, &average, column)?;
    }
    let h = match second {
        true => second_arrays(passes, fixed, filled, column)?,
        false => 0.0,
    };
    let parts = Parts {
        first: first.is_some(),
        second,
        h,
    };
    let run = values(fixed, filled, &parts);
    let start = match fixed.magnitude {
        true => run.stencil.unwrap_or(run.len),
        false => 0,
    };
    if run.len == start {
        return Ok(());
    }
    group_pass(passes, fixed, pass, &run.values[start..run.len], z, into)
}
