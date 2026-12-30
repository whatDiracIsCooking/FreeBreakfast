//! The layout of [`k2`](super::k2())'s scratch on gpu0 and its tenants
//! carved: [`K2Spans`] and [`K2Tenants`].

use contracts::debug_requires;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_core::{le, lt};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_integrals::df_eri::{EriDims, Past};

use super::{GPU0, MOVED, ROOT, STACKS};
use crate::cubic::{self};
use crate::orbital_pairs::Pairs;
use crate::third_derivative::Rotations;
use crate::{derivative, exy, hessian_explicit, sa_terms};

/// What [`K2Spans::new`] lays out for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    pub(super) n: usize,
    pub(super) m: usize,
    pub(super) nc: usize,
    pub(super) a: usize,
    pub(super) q: usize,
    pub(super) count: usize,
    pub(super) dim: usize,
    pub(super) roots: usize,
    pub(super) size: usize,
    pub(super) atoms: usize,
    pub(super) most: usize,
    pub(super) rotations: Rotations,
}

/// Holds the layout of the scratch of [`k2`](super::k2()) on gpu0, the first tenants of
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
pub(super) struct AverageSpans {
    pub(super) terms: sa_terms::Spans,
    pub(super) kappa: Span<f64>,
    pub(super) h_gamma: Span<f64>,
    pub(super) h_gamma2: Span<f64>,
    pub(super) h_fock_t: Span<f64>,
    pub(super) h_fock_k: Span<f64>,
    pub(super) kappa_z: Span<f64>,
    pub(super) product: Span<f64>,
    pub(super) moved: Span<f64>,
    pub(super) rdms: Span<f64>,
    pub(super) h_ci: Span<f64>,
    pub(super) h_base: Span<f64>,
    pub(super) h_rdms: Span<f64>,
    pub(super) h_stacks: Span<f64>,
    /// g_st's weights, `w_r / 2` twice over.
    pub(super) halves: Vec<f64>,
}

/// [`AverageSpans`] carved.
pub(super) struct AverageTenants<'a> {
    pub(super) terms: sa_terms::Tenants<'a>,
    pub(super) kappa: DeviceScratch<'a, f64>,
    pub(super) h_gamma: PinnedScratch<'a, f64>,
    pub(super) h_gamma2: PinnedScratch<'a, f64>,
    pub(super) h_fock_t: PinnedScratch<'a, f64>,
    pub(super) h_fock_k: PinnedScratch<'a, f64>,
    pub(super) kappa_z: DeviceScratch<'a, f64>,
    pub(super) product: DeviceScratch<'a, f64>,
    pub(super) moved: DeviceScratch<'a, f64>,
    pub(super) rdms: DeviceScratch<'a, f64>,
    /// The roots c, λ^z's rows and Θ, z's rows and Θ, `c ± ½ A_z c`, then
    /// [`densities::ci_rows`](crate::cubic::densities::ci_rows)' two `2 R` vectors.
    pub(super) h_ci: Option<PinnedScratch<'a, f64>>,
    /// ḡ + T̄_λ, the CI side's base, through its upload.
    pub(super) h_base: Option<PinnedScratch<'a, f64>>,
    /// T̄_z, T̄_λ and ½ g_st, each γ then Γ.
    pub(super) h_rdms: PinnedScratch<'a, f64>,
    /// [`STACKS`] stacks of `3 n_atom n_mo²`.
    pub(super) h_stacks: PinnedScratch<'a, f64>,
    pub(super) halves: Vec<f64>,
}

/// [`K2Spans`] carved for one body ([`K2Spans::carve`]): [`k2`](super::k2()) runs in
/// them a run after a run.
pub struct K2Tenants<'a> {
    pub(super) shape: Shape,
    pub(super) explicit: hessian_explicit::Tenants<'a>,
    pub(super) walk: derivative::Tenants<'a>,
    pub(super) connection: exy::Tenants<'a>,
    pub(super) group: cubic::k2::Tenants<'a>,
    pub(super) terms: sa_terms::Tenants<'a>,
    pub(super) packed: DeviceScratch<'a, f64>,
    pub(super) kappa: DeviceScratch<'a, f64>,
    pub(super) overlap: DeviceScratch<'a, f64>,
    pub(super) half: DeviceScratch<'a, f64>,
    pub(super) tau: DeviceScratch<'a, f64>,
    pub(super) h_io: Option<PinnedScratch<'a, f64>>,
    pub(super) h_gamma: PinnedScratch<'a, f64>,
    pub(super) h_gamma2: PinnedScratch<'a, f64>,
    pub(super) h_fock_t: PinnedScratch<'a, f64>,
    pub(super) h_fock_k: PinnedScratch<'a, f64>,
    pub(super) h_store: PinnedScratch<'a, f64>,
    pub(super) h_partner: PinnedScratch<'a, f64>,
    pub(super) h_exy: PinnedScratch<'a, f64>,
    pub(super) h_column: PinnedScratch<'a, f64>,
    pub(super) average: Option<AverageTenants<'a>>,
}

/// What a layout is sized from: the manager's dimensions, the atoms, the
/// `(n_mo, n_core, n_act)` orbitals, the two string sets and a run's atoms
/// at most.
#[derive(Clone, Copy)]
struct Request<'a> {
    dims: &'a EriDims,
    n_atom: usize,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    alpha: &'a StringSet,
    beta: &'a StringSet,
    most: usize,
}

impl AverageSpans {
    /// The average's tenants at `weights` over determinants `dim`, the next
    /// of `device` and `pinned`.
    fn lay(
        device: &mut Layout,
        pinned: &mut Layout,
        request: &Request<'_>,
        dim: usize,
        weights: &[f64],
    ) -> Result<Self> {
        let Request {
            dims,
            n_atom,
            n_mo: m,
            n_core,
            n_act: a,
            most,
            ..
        } = *request;
        let (n, n3, roots) = (dims.n_ao, 3 * n_atom, weights.len());
        let orbitals = (m, n_core, a);
        let lr = dim * roots;
        let ga = a * a + a.pow(4);
        let halves = weights.iter().chain(weights).map(|w| 0.5 * w).collect();
        Ok(Self {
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
    }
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
    ) -> Result<Self> {
        let request = Request {
            dims,
            n_atom,
            n_mo: orbitals.0,
            n_core: orbitals.1,
            n_act: orbitals.2,
            alpha: sets.0,
            beta: sets.1,
            most,
        };
        Self::lay(
            &mut Layout::new(),
            &mut Layout::new(),
            &request,
            &ROOT,
            0,
            false,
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
    ) -> Result<Self> {
        let request = Request {
            dims,
            n_atom,
            n_mo: orbitals.0,
            n_core: orbitals.1,
            n_act: orbitals.2,
            alpha: sets.0,
            beta: sets.1,
            most,
        };
        Self::lay(layouts.0, layouts.1, &request, weights, root, true)
    }

    /// [`Self::new`]'s layout over `n_roots` roots with no average's
    /// tenants, the next tenants of `layouts`, for
    /// [`mixture`](crate::df_cubic::mixture): [`k2`](super::k2()) at any
    /// root's point, λ^z in that root's one-hot layout (the packed
    /// pairs, every root's CI rows, then Θ at the pairs holding the root).
    pub(in crate::df_cubic) fn roots(
        layouts: (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: (&StringSet, &StringSet),
        n_roots: usize,
        most: usize,
    ) -> Result<Self> {
        let first: Vec<f64> = (0..n_roots).map(|r| f64::from(u8::from(r == 0))).collect();
        let request = Request {
            dims,
            n_atom,
            n_mo: orbitals.0,
            n_core: orbitals.1,
            n_act: orbitals.2,
            alpha: sets.0,
            beta: sets.1,
            most,
        };
        Self::lay(layouts.0, layouts.1, &request, &first, 0, false)
    }

    /// This layout with the columns λ^x, z and z^x at every pair's rotation,
    /// an equal pair's θ in its slot ([`Rotations::Every`]) and not only
    /// the rotating pairs': for columns along a path that turns the
    /// equal-weight roots. E_SA is invariant under θ at the point, so only
    /// ½ g_st's second-order roots ½ {A_λ, A_z} c_r have it. The spans are
    /// the same.
    #[must_use]
    pub fn with_every_rotation(mut self) -> Self {
        let pairs = self.shape.roots * (self.shape.roots - 1) / 2;
        self.shape.size = self.shape.count + self.shape.dim * self.shape.roots + pairs;
        self.shape.rotations = Rotations::Every;
        self
    }

    /// The constructors' layout past `device` and `pinned` at root `root`
    /// of `weights`, the average's tenants when `averaged`.
    fn lay(
        device: &mut Layout,
        pinned: &mut Layout,
        request: &Request<'_>,
        weights: &[f64],
        root: usize,
        averaged: bool,
    ) -> Result<Self> {
        let Request {
            dims,
            n_atom,
            n_mo,
            n_core,
            n_act,
            alpha,
            beta,
            most,
        } = *request;
        let (n, q, m, a) = (dims.n_ao, dims.n_aux, n_mo, n_act);
        let orbitals = (m, n_core, a);
        let (o, n3) = (n_core + a, 3 * n_atom);
        let count = Pairs::new(m, n_core, a)?.count();
        let dim = alpha.count() * beta.count();
        let roots = weights.len();
        #[expect(
            clippy::disallowed_macros,
            reason = "root I's one-hot weights, n_roots numbers, once at layout"
        )]
        let mut one_hot = vec![0.0; roots];
        one_hot[root] = 1.0;
        let start: Past = (device.bytes(), pinned.bytes()).into();
        let explicit =
            hessian_explicit::Spans::past(start, dims, n_atom, orbitals, most).with_rotation();
        let _: Span<u8> = device.span(explicit.gpu0().0 - start.device);
        let _: Span<u8> = pinned.span(explicit.gpu0().1 - start.pinned);
        let sizing = SigmaSpans::new(&mut Layout::new(), alpha, beta)?;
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
        let average = if averaged {
            Some(AverageSpans::lay(device, pinned, request, dim, weights)?)
        } else {
            None
        };
        let mut spans = Self {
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
