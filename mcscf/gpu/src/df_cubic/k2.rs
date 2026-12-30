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
//! | the CI side, K_z on ḡ + T̄_λ with ½ g_st | C | (1, 1) | along K_z at ḡ + T̄_λ, and `transition` at [`densities::ci_rows`]' vectors |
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

use std::borrow::Cow;
use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::v_potential_en::PointCharge;
use fb_recipes::congruence;

use crate::cubic::densities::{self, FirstOrder, STENCIL};
use crate::cubic::{self, k2::Weighted};
use crate::derivative::{self, Point};
use crate::orbital_pairs::Pairs;
use crate::sa_terms::{self, Transition};
use crate::third_derivative::Rotations;
use crate::zvector::rotating_pairs;
use crate::{OP_N, OP_T, as_i32, exy, hessian_explicit, home};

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

/// What [`K2Spans::new`] lays out for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    n: usize,
    m: usize,
    nc: usize,
    a: usize,
    q: usize,
    count: usize,
    dim: usize,
    roots: usize,
    size: usize,
    atoms: usize,
    most: usize,
    rotations: Rotations,
}

/// Holds the layout of the scratch of [`k2`] on gpu0, the first tenants of
/// the step's lease ([`Self::averaged`]'s go past a caller's).
///
/// In order: the rotated explicit pass's
/// ([`hessian_explicit::Spans::with_rotation`], first, where its manager's
/// records go), the walk's with its rotation ([`derivative::Spans`], runs of
/// `most` atoms), the connection's with its rotation ([`exy::Spans`]),
/// [`cubic::k2::Spans`] and z_c's ([`sa_terms::Spans::with_z`], at root I's
/// one-hot weights); then on the device λ^z's pairs, K (`n_mo²`), S^z
/// (`n_ao²`), S^z C and τ^z (`n_mo²`); pinned the copies' host end, γ_T,
/// Γ_T, the two F^\[x\] stacks (`3 n_atom n_mo²` each), the explicit pass's
/// store and partner (`n_aux n_occ n_mo` each), e^xy (`(3 n_atom)²`) and
/// λ^z's column at root I's one-hot layout. At a state average
/// ([`Self::averaged`]), the average's z_c with its active space at a
/// caller's orbitals ([`sa_terms::Spans::with_orbitals`], `2 n_roots`
/// vectors), its K, γ_T, Γ_T and two stacks again; and the second-order
/// values' (the module's): on the device K_z, the product's generator
/// (`n_mo²` each), the displaced orbital sets (`12 n_ao n_mo`) and ḡ + T̄_λ;
/// pinned the roots, the two directions and the vectors (`9 dim n_roots + 2
/// n_roots²`), ḡ + T̄_λ's upload end, T̄_z, T̄_λ and ½ g_st, and 19 stacks.
/// A caller's own tenants go past [`Self::bytes`].
pub struct K2Spans {
    shape: Shape,
    bytes: (usize, usize),
    explicit: hessian_explicit::Spans,
    walk: derivative::Spans,
    connection: exy::Spans,
    group: cubic::k2::Spans,
    terms: sa_terms::Spans,
    packed: Span<f64>,
    kappa: Span<f64>,
    overlap: Span<f64>,
    half: Span<f64>,
    tau: Span<f64>,
    h_io: Span<f64>,
    h_gamma: Span<f64>,
    h_gamma2: Span<f64>,
    h_fock_t: Span<f64>,
    h_fock_k: Span<f64>,
    h_store: Span<f64>,
    h_partner: Span<f64>,
    h_exy: Span<f64>,
    h_column: Span<f64>,
    average: Option<AverageSpans>,
}

/// [`K2Spans`]' tenants for a state average's 𝔡_{z^z}, at its weights,
/// and its second-order values.
struct AverageSpans {
    terms: sa_terms::Spans,
    kappa: Span<f64>,
    h_gamma: Span<f64>,
    h_gamma2: Span<f64>,
    h_fock_t: Span<f64>,
    h_fock_k: Span<f64>,
    kappa_z: Span<f64>,
    product: Span<f64>,
    moved: Span<f64>,
    rdms: Span<f64>,
    h_ci: Span<f64>,
    h_base: Span<f64>,
    h_rdms: Span<f64>,
    h_stacks: Span<f64>,
    /// g_st's weights, `w_r / 2` twice over.
    halves: Vec<f64>,
}

/// [`AverageSpans`] carved.
struct AverageTenants<'a> {
    terms: sa_terms::Tenants<'a>,
    kappa: DeviceScratch<'a, f64>,
    h_gamma: PinnedScratch<'a, f64>,
    h_gamma2: PinnedScratch<'a, f64>,
    h_fock_t: PinnedScratch<'a, f64>,
    h_fock_k: PinnedScratch<'a, f64>,
    kappa_z: DeviceScratch<'a, f64>,
    product: DeviceScratch<'a, f64>,
    moved: DeviceScratch<'a, f64>,
    rdms: DeviceScratch<'a, f64>,
    /// The roots c, λ^z's rows and Θ, z's rows and Θ, `c ± ½ A_z c`, then
    /// [`densities::ci_rows`]' two `2 R` vectors.
    h_ci: Option<PinnedScratch<'a, f64>>,
    /// ḡ + T̄_λ, the CI side's base, through its upload.
    h_base: Option<PinnedScratch<'a, f64>>,
    /// T̄_z, T̄_λ and ½ g_st, each γ then Γ.
    h_rdms: PinnedScratch<'a, f64>,
    /// [`STACKS`] stacks of `3 n_atom n_mo²`.
    h_stacks: PinnedScratch<'a, f64>,
    halves: Vec<f64>,
}

/// [`K2Spans`] carved for one body ([`K2Spans::carve`]): [`k2`] runs in
/// them a run after a run.
pub struct K2Tenants<'a> {
    shape: Shape,
    explicit: hessian_explicit::Tenants<'a>,
    walk: derivative::Tenants<'a>,
    connection: exy::Tenants<'a>,
    group: cubic::k2::Tenants<'a>,
    terms: sa_terms::Tenants<'a>,
    packed: DeviceScratch<'a, f64>,
    kappa: DeviceScratch<'a, f64>,
    overlap: DeviceScratch<'a, f64>,
    half: DeviceScratch<'a, f64>,
    tau: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
    h_gamma: PinnedScratch<'a, f64>,
    h_gamma2: PinnedScratch<'a, f64>,
    h_fock_t: PinnedScratch<'a, f64>,
    h_fock_k: PinnedScratch<'a, f64>,
    h_store: PinnedScratch<'a, f64>,
    h_partner: PinnedScratch<'a, f64>,
    h_exy: PinnedScratch<'a, f64>,
    h_column: PinnedScratch<'a, f64>,
    average: Option<AverageTenants<'a>>,
}

impl K2Spans {
    /// The state-specific layout for `n_atom` atoms at `(n_mo, n_core,
    /// n_act)` orbitals of the manager of `dims` and the strings `sets`, the
    /// walks in runs of at most `most` atoms: the step's `mem_budget`
    /// declares [`Self::bytes`] on gpu0 and [`Self::others`] on every other
    /// GPU.
    ///
    /// # Errors
    /// [`SigmaSpans::new`]'s, which sizes the walk's tenants, and
    /// [`sa_terms::Spans::new`]'s.
    #[debug_requires(
        le!(1, most) && le!(most, n_atom),
        "a run is at least one atom and at most every atom"
    )]
    pub fn new(
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: (&StringSet, &StringSet),
        most: usize,
    ) -> Result<K2Spans> {
        K2Spans::lay(
            (&mut Layout::new(), &mut Layout::new()),
            (dims, n_atom),
            orbitals,
            sets,
            (&ROOT, 0, false),
            most,
        )
    }

    /// [`Self::new`]'s layout at root `root` of a state average at
    /// `weights` over the roots of `sets`, with the average's tenants, the
    /// next tenants of `device` and `pinned` on gpu0: the manager's passes
    /// start past what those hold, on every GPU.
    ///
    /// # Errors
    /// As [`Self::new`]'s.
    #[debug_requires(
        le!(1, most) && le!(most, n_atom),
        "a run is at least one atom and at most every atom"
    )]
    #[debug_requires(lt!(root, weights.len()), "the root is one of the average's")]
    pub fn averaged(
        layouts: (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: (&StringSet, &StringSet),
        (weights, root): (&[f64], usize),
        most: usize,
    ) -> Result<K2Spans> {
        K2Spans::lay(
            layouts,
            (dims, n_atom),
            orbitals,
            sets,
            (weights, root, true),
            most,
        )
    }

    /// [`Self::new`]'s layout over `n_roots` roots with no average's
    /// tenants, the next tenants of `layouts`, for [`super::mixture`]: [`k2`]
    /// at any root's point, λ^z in that root's one-hot layout (the packed
    /// pairs, every root's CI rows, then Θ at the pairs holding the root).
    pub(super) fn roots(
        layouts: (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: (&StringSet, &StringSet),
        n_roots: usize,
        most: usize,
    ) -> Result<K2Spans> {
        let first: Vec<f64> = (0..n_roots).map(|r| f64::from(u8::from(r == 0))).collect();
        K2Spans::lay(
            layouts,
            (dims, n_atom),
            orbitals,
            sets,
            (&first, 0, false),
            most,
        )
    }

    /// This layout with the columns λ^x, z and z^x at every pair's rotation,
    /// an equal pair's θ in its slot ([`Rotations::Every`]) and not only
    /// the rotating pairs': for columns along a path that turns the
    /// equal-weight roots. E_SA is invariant under θ at the point, so only
    /// ½ g_st's second-order roots ½ {A_λ, A_z} c_r have it. The spans are
    /// the same.
    #[must_use]
    pub fn with_every_rotation(mut self) -> K2Spans {
        let pairs = self.shape.roots * (self.shape.roots - 1) / 2;
        self.shape.size = self.shape.count + self.shape.dim * self.shape.roots + pairs;
        self.shape.rotations = Rotations::Every;
        self
    }

    /// The constructors' layout past `device` and `pinned`, the
    /// average's tenants when `averaged`.
    #[expect(
        clippy::too_many_lines,
        reason = "one layout: every span's length is read off the same dimensions, in the order they lie"
    )]
    fn lay(
        (device, pinned): (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        (n_mo, n_core, n_act): (usize, usize, usize),
        sets: (&StringSet, &StringSet),
        (weights, root, averaged): (&[f64], usize, bool),
        most: usize,
    ) -> Result<K2Spans> {
        let (n, q, m, a) = (dims.n_ao, dims.n_aux, n_mo, n_act);
        let orbitals = (m, n_core, a);
        let (o, n3) = (n_core + a, 3 * n_atom);
        let count = Pairs::new(m, n_core, a)?.count();
        let dim = sets.0.count() * sets.1.count();
        let roots = weights.len();
        #[expect(
            clippy::disallowed_macros,
            reason = "root I's one-hot weights, n_roots numbers, once at layout"
        )]
        let mut one_hot = vec![0.0; roots];
        one_hot[root] = 1.0;
        let start = (device.bytes(), pinned.bytes());
        let explicit =
            hessian_explicit::Spans::past(start, dims, n_atom, orbitals, most).with_rotation();
        let _: Span<u8> = device.span(explicit.gpu0().0 - start.0);
        let _: Span<u8> = pinned.span(explicit.gpu0().1 - start.1);
        let sizing = SigmaSpans::new(&mut Layout::new(), sets.0, sets.1)?;
        let walk = derivative::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            &sizing,
            orbitals,
            (roots, most),
        )
        .with_rotation((&mut *device, &mut *pinned));
        let connection =
            exy::Spans::new((&mut *device, &mut *pinned), dims, n_atom, orbitals, most)
                .with_rotation(&mut *device);
        let group = cubic::k2::Spans::new((&mut *device, &mut *pinned), dims, n_atom, orbitals);
        let terms = sa_terms::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            orbitals,
            (dim, &one_hot),
            (most, 0),
        )?
        .with_z((&mut *device, &mut *pinned), n_atom);
        let lr = dim * roots;
        let ga = a * a + a.pow(4);
        let average = if averaged {
            let halves = weights.iter().chain(weights).map(|w| 0.5 * w).collect();
            Some(AverageSpans {
                terms: sa_terms::Spans::new(
                    (&mut *device, &mut *pinned),
                    dims,
                    orbitals,
                    (dim, weights),
                    (most, 0),
                )?
                .with_z((&mut *device, &mut *pinned), n_atom)
                .with_orbitals((&mut *device, &mut *pinned), dims, 2 * roots),
                kappa: device.span(m * m),
                h_gamma: pinned.span(a * a),
                h_gamma2: pinned.span(a.pow(4)),
                h_fock_t: pinned.span(n3 * m * m),
                h_fock_k: pinned.span(n3 * m * m),
                kappa_z: device.span(m * m),
                product: device.span(m * m),
                moved: device.span(MOVED * n * m),
                rdms: device.span(ga),
                h_ci: pinned.span(9 * lr + 2 * roots * roots),
                h_base: pinned.span(ga),
                h_rdms: pinned.span(3 * ga),
                h_stacks: pinned.span(STACKS * n3 * m * m),
                halves,
            })
        } else {
            None
        };
        let mut spans = K2Spans {
            shape: Shape {
                n,
                m,
                nc: n_core,
                a,
                q,
                count,
                dim,
                roots,
                size: count + dim * roots + Rotations::Unequal.slots(weights),
                atoms: n_atom,
                most,
                rotations: Rotations::Unequal,
            },
            bytes: (0, 0),
            explicit,
            walk,
            connection,
            group,
            terms,
            packed: device.span(count),
            kappa: device.span(m * m),
            overlap: device.span(n * n),
            half: device.span(n * m),
            tau: device.span(m * m),
            h_io: pinned.span(count.max(n * n)),
            h_gamma: pinned.span(a * a),
            h_gamma2: pinned.span(a.pow(4)),
            h_fock_t: pinned.span(n3 * m * m),
            h_fock_k: pinned.span(n3 * m * m),
            h_store: pinned.span(q * o * m),
            h_partner: pinned.span(q * o * m),
            h_exy: pinned.span(n3 * n3),
            h_column: pinned.span(count + dim * roots + Rotations::Unequal.slots(&one_hot)),
            average,
        };
        spans.bytes = (device.bytes(), pinned.bytes());
        Ok(spans)
    }

    /// The `(device, pinned)` bytes on gpu0, the manager's tenants included.
    #[must_use]
    pub fn bytes(&self) -> (usize, usize) {
        self.bytes
    }

    /// The `(device, pinned)` bytes on every other GPU: the explicit pass's
    /// resident scratch there ([`hessian_explicit::Spans::others`]).
    #[must_use]
    pub fn others(&self) -> (usize, usize) {
        self.explicit.others()
    }

    /// The tenants carved from `scratch`, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> K2Tenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        let pin = |span| scratch.pinned(GPU0, span);
        K2Tenants {
            shape: self.shape,
            explicit: self.explicit.carve(scratch),
            walk: self.walk.carve(scratch),
            connection: self.connection.carve(scratch),
            group: self.group.carve(scratch),
            terms: self.terms.carve(scratch),
            packed: dev(self.packed),
            kappa: dev(self.kappa),
            overlap: dev(self.overlap),
            half: dev(self.half),
            tau: dev(self.tau),
            h_io: Some(pin(self.h_io)),
            h_gamma: pin(self.h_gamma),
            h_gamma2: pin(self.h_gamma2),
            h_fock_t: pin(self.h_fock_t),
            h_fock_k: pin(self.h_fock_k),
            h_store: pin(self.h_store),
            h_partner: pin(self.h_partner),
            h_exy: pin(self.h_exy),
            h_column: pin(self.h_column),
            average: self.average.map(|average| AverageTenants {
                terms: average.terms.carve(scratch),
                kappa: dev(average.kappa),
                h_gamma: pin(average.h_gamma),
                h_gamma2: pin(average.h_gamma2),
                h_fock_t: pin(average.h_fock_t),
                h_fock_k: pin(average.h_fock_k),
                kappa_z: dev(average.kappa_z),
                product: dev(average.product),
                moved: dev(average.moved),
                rdms: dev(average.rdms),
                h_ci: Some(pin(average.h_ci)),
                h_base: Some(pin(average.h_base)),
                h_rdms: pin(average.h_rdms),
                h_stacks: pin(average.h_stacks),
                halves: average.halves,
            }),
        }
    }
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
                direction(&average.z[count..], c, (layout, rotations), (d_z, theta_z));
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
                manager,
                (dims, bases),
                held,
                walk,
                (atoms, most),
                (h_x, fit.1),
                (point, kappa_z),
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
                &at_weights(column, head, (layout, rotations)),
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
                manager,
                (dims, bases),
                held,
                walk,
                (atoms, most),
                (h_x, fit.1),
                (average.point, part(&at.kappa, 0, m2)),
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
                manager,
                (dims, bases),
                held,
                (&mut *walk, &mut *sigma, sets),
                (tenants_shape, at),
                input,
                &average,
                (column, (kappa_z, part(&*tau, 0, m2))),
                h,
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

/// F^\[x\] along `kappa` at `point`'s RDMs into `fock` (`3 n_atom n_mo²`),
/// [`derivative::Tenants::fock_rotated`] over runs of at most `most` of
/// the `atoms` atoms.
///
/// # Errors
/// `fock_rotated`'s.
#[expect(
    clippy::too_many_arguments,
    reason = "the manager's passes, the walk, the runs, the integrals, the point and the stack"
)]
#[track_caller]
fn fock_along(
    manager: &EriManager,
    (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
    held: &mut Held<'_>,
    walk: &mut derivative::Tenants<'_>,
    (atoms, most): (usize, usize),
    (h_x, m1): (&[f64], Part<'_, f64>),
    (point, kappa): (&Point<'_>, Part<'_, f64>),
    fock: &mut [f64],
) -> Status {
    let (n2, m2) = (dims.n_ao * dims.n_ao, kappa.len());
    for start in (0..atoms).step_by(most) {
        let end = (start + most).min(atoms);
        walk.fock_rotated(
            manager,
            (dims, bases),
            held,
            start..end,
            &h_x[3 * start * n2..3 * end * n2],
            m1,
            point,
            kappa,
            &mut fock[3 * start * m2..3 * end * m2],
        )?;
    }
    Ok(())
}

/// The second-order values' arrays at one coordinate (the module's),
/// into `at`: T̄_λ by z_c along λ^z's `column` at the average, ḡ + T̄_λ up
/// and F^\[x\] along K_z there, the product's generator and F^\[x\]
/// along it, ½ g_st and its F^\[x\] at C; then, at a nonzero step `h`,
/// each [`STENCIL`] point's orbitals C (1 + s_k K_λ), its F^\[x\] along
/// K_z and T̄_z with its F^\[x\] there, and the explicit side's orbitals
/// C (1 + s_k (K_λ + τ^z)). `at` holds the roots, z's direction, `c ± ½
/// A_z c` and K_z already.
///
/// # Errors
/// The passes', an enqueue's and a read's.
#[expect(
    clippy::too_many_arguments,
    reason = "the manager's passes, the walk and the CI, the tenants, the inputs, the coordinate and the step"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the CI side, the product, then the stencil's points"
)]
#[track_caller]
fn second_order(
    manager: &EriManager,
    (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
    held: &mut Held<'_>,
    (walk, sigma, sets): (
        &mut derivative::Tenants<'_>,
        &mut Sigma<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    (shape, at): (Shape, &mut AverageTenants<'_>),
    input: &K2Inputs<'_>,
    average: &K2Average<'_>,
    (column, (kappa_lambda, tau)): (&[f64], (Part<'_, f64>, Part<'_, f64>)),
    h: f64,
) -> Status {
    let Shape {
        n,
        m,
        a,
        count,
        dim,
        roots,
        atoms,
        most,
        rotations,
        ..
    } = shape;
    let (nm, m2, a2, lr, r2) = (n * m, m * m, a * a, dim * roots, roots * roots);
    let (ga, stride) = (a2 + a.pow(4), 3 * atoms * m2);
    let (ni, mi) = (as_i32(n)?, as_i32(m)?);
    let K2Inputs {
        first: (s_x, h_x),
        fit,
        active,
        ..
    } = *input;
    let point = average.point;
    let AverageTenants {
        terms,
        kappa_z,
        product,
        moved,
        rdms,
        h_ci,
        h_base,
        h_rdms,
        h_stacks,
        halves,
        ..
    } = at;
    let ci = h_ci.as_mut().expect("the roots' host end is home");
    let (c, rest) = ci.split_at_mut(lr);
    let (d_lambda, rest) = rest.split_at_mut(lr);
    let (theta_lambda, rest) = rest.split_at_mut(r2);
    let (d_z, rest) = rest.split_at_mut(lr);
    let (theta_z, rest) = rest.split_at_mut(r2);
    let (plus_z, rest) = rest.split_at_mut(lr);
    let (minus_z, rest) = rest.split_at_mut(lr);
    let (up, rest) = rest.split_at_mut(2 * lr);
    let down = &mut rest[..2 * lr];
    direction(
        &column[count..],
        c,
        (point.weights, rotations),
        (d_lambda, theta_lambda),
    );
    densities::ci_rows(c, (d_lambda, theta_lambda), (d_z, theta_z), (up, down));
    let (t_z, rest) = h_rdms.split_at_mut(a2);
    let (t_z2, rest) = rest.split_at_mut(ga - a2);
    let (t_lambda, rest) = rest.split_at_mut(a2);
    let (t_lambda2, rest) = rest.split_at_mut(ga - a2);
    let (half, rest) = rest.split_at_mut(a2);
    let half2 = &mut rest[..ga - a2];
    let (side, rest) = h_stacks.split_at_mut(stride);
    let (along_product, rest) = rest.split_at_mut(stride);
    let (half_fock, rest) = rest.split_at_mut(stride);
    let (along, at_t) = rest.split_at_mut(STENCIL.len() * stride);
    let k_z = part(&*kappa_z, 0, m2);
    // T̄_λ, its F^[x] dropped into the CI side's stack.
    terms.z_c(
        manager,
        (dims, bases),
        held,
        (&mut *walk, &mut *sigma, sets),
        (s_x, h_x),
        fit.1,
        point,
        active,
        &at_weights(column, count + lr, (point.weights, rotations)),
        Transition {
            gamma: &mut *t_lambda,
            gamma2: &mut *t_lambda2,
            fock: &mut *side,
        },
    )?;
    // The CI side: F^[x] along K_z at ḡ + T̄_λ.
    let mut base = home(h_base, "CI side's upload");
    for (i, to) in base[..ga].iter_mut().enumerate() {
        let bar = if i < a2 {
            average.rdms.0[i]
        } else {
            average.rdms.1[i - a2]
        };
        *to = bar
            + if i < a2 {
                t_lambda[i]
            } else {
                t_lambda2[i - a2]
            };
    }
    base = turn_read!(
        held.gpu(GPU0)
            .stream()
            .upload(&mut part_mut(&mut *rdms, 0, ga), base)?
    )?;
    *h_base = Some(base);
    let at_side = Point {
        rdms: (part(&*rdms, 0, a2), part(&*rdms, a2, ga - a2)),
        ..*point
    };
    fock_along(
        manager,
        (dims, bases),
        held,
        walk,
        (atoms, most),
        (h_x, fit.1),
        (&at_side, k_z),
        side,
    )?;
    // The product: −K_z − ½ [K_λ, K_z], F^[x] along it at ḡ.
    densities::product(held.gpu(GPU0), (kappa_lambda, k_z), &mut *product)?;
    fock_along(
        manager,
        (dims, bases),
        held,
        walk,
        (atoms, most),
        (h_x, fit.1),
        (point, part(&*product, 0, m2)),
        along_product,
    )?;
    // g_st and F^[x] there at C, halved.
    terms.transition(
        manager,
        (dims, bases),
        held,
        (&mut *walk, &mut *sigma, sets),
        (s_x, h_x),
        fit.1,
        point,
        (point.c, Some(active)),
        (&halves[..], &*up, &*down),
        Transition {
            gamma: &mut *half,
            gamma2: &mut *half2,
            fock: &mut *half_fock,
        },
    )?;
    for x in half
        .iter_mut()
        .chain(half2.iter_mut())
        .chain(half_fock.iter_mut())
    {
        *x *= 0.5;
    }
    if h == 0.0 {
        return Ok(());
    }
    // Each point: C (1 + s_k K_λ), T̄_z and F^[x] there, F^[x] along K_z.
    for (k, &(offset, _, _)) in STENCIL.iter().enumerate() {
        densities::displace(
            held.gpu(GPU0),
            (point.c, kappa_lambda),
            offset * h,
            &mut part_mut(&mut *moved, k * nm, nm),
        )?;
        let orbitals = part(&*moved, k * nm, nm);
        terms.transition(
            manager,
            (dims, bases),
            held,
            (&mut *walk, &mut *sigma, sets),
            (s_x, h_x),
            fit.1,
            point,
            (orbitals, None),
            (point.weights, &*plus_z, &*minus_z),
            Transition {
                gamma: &mut *t_z,
                gamma2: &mut *t_z2,
                fock: &mut at_t[k * stride..][..stride],
            },
        )?;
        let displaced = Point {
            c: orbitals,
            ..*point
        };
        fock_along(
            manager,
            (dims, bases),
            held,
            walk,
            (atoms, most),
            (h_x, fit.1),
            (&displaced, k_z),
            &mut along[k * stride..][..stride],
        )?;
    }
    // The explicit side: C (1 + s_k (K_λ + τ^z)).
    let gpu = held.gpu(GPU0);
    let explicit = STENCIL.iter().filter(|&&(_, we, _)| we != 0.0);
    for (j, &(offset, _, _)) in explicit.enumerate() {
        let s = offset * h;
        let mut to = part_mut(&mut *moved, (STENCIL.len() + j) * nm, nm);
        densities::displace(gpu, (point.c, kappa_lambda), s, &mut to)?;
        gpu.gemm(
            OP_N, OP_N, ni, mi, mi, s, &point.c, ni, &tau, mi, 1.0, &mut to, ni,
        )?;
    }
    Ok(())
}

/// `column` in the layout `sa_terms::Tenants::z_c` takes, Θ at the rotating
/// pairs alone past `head`: an equal pair's transition Σ_r w_r is
/// antisymmetric in it, zero.
fn at_weights<'a>(
    column: &'a [f64],
    head: usize,
    (weights, rotations): (&[f64], Rotations),
) -> Cow<'a, [f64]> {
    if rotations == Rotations::Unequal || rotating_pairs(weights).all(|rotates| rotates) {
        return Cow::Borrowed(column);
    }
    let theta = (column[head..].iter().zip(rotating_pairs(weights)))
        .filter_map(|(&value, rotates)| rotates.then_some(value));
    Cow::Owned(column[..head].iter().copied().chain(theta).collect())
}

/// A column's CI rows and Θ (`column`, past its pairs) at `weights` as
/// [`densities::ci_rows`]' direction over the roots `roots`: `d` the rows
/// taken off every root, `theta` Θ R × R, Θ_sr at `s + R r`, from the
/// slots at the pairs `rotations` keeps (`sa_terms::Tenants::z_c`'s dc).
fn direction(
    column: &[f64],
    roots: &[f64],
    (weights, rotations): (&[f64], Rotations),
    (d, theta): (&mut [f64], &mut [f64]),
) {
    let nr = weights.len();
    let (lr, dim) = (roots.len(), roots.len() / nr);
    d.copy_from_slice(&column[..lr]);
    for r in 0..nr {
        for s in 0..nr {
            let c_s = &roots[s * dim..][..dim];
            let d_r = &mut d[r * dim..][..dim];
            let overlap: f64 = c_s.iter().zip(&*d_r).map(|(x, y)| x * y).sum();
            for (to, x) in d_r.iter_mut().zip(c_s) {
                *to -= overlap * x;
            }
        }
    }
    theta.fill(0.0);
    let mut slots = column[lr..].iter();
    let pairs = (0..nr).flat_map(|low| (low + 1..nr).map(move |high| (low, high)));
    for ((low, high), rotates) in pairs.zip(rotations.pairs(weights)) {
        if rotates && let Some(&value) = slots.next() {
            theta[high + nr * low] = value;
            theta[low + nr * high] = -value;
        }
    }
}

/// `Σ_s Θ_sr c_s` added to each root r's block of `into`, the roots `roots`
/// and Θ [`direction`]'s.
fn rotate(roots: &[f64], theta: &[f64], into: &mut [f64]) {
    let nr = theta.len().isqrt();
    let dim = roots.len() / nr;
    for r in 0..nr {
        for s in 0..nr {
            let weight = theta[s + nr * r];
            for (to, c_s) in into[r * dim..][..dim]
                .iter_mut()
                .zip(&roots[s * dim..][..dim])
            {
                *to += weight * c_s;
            }
        }
    }
}
