//! `casscf_cubic_response`'s state-specific groups k = 1 and k = 0
//! (`docs/casscf_cubic.md`, "A state average's root", "Steps") at z =
//! z^x = 0, each added into a `(3 n_atom)³` accumulator at `(x 3 n_atom +
//! y) 3 n_atom + z`, hartree/bohr³:
//!
//! ```text
//! k = 1   Σ_(xy|z) λ^x·𝒜_I^z λ^y
//! k = 0   𝒯_I(λ^x, λ^y, λ^z)
//! ```
//!
//! both at the root's one weight, over the Hessian's CP columns λ^x on
//! the host, one a coordinate in the operator's layout. k = 1 is
//! [`k1::Tenants::products`] at (a, b) = (λ, λ), each coordinate's block
//! added at its three splits by [`split`]; k = 0 is
//! [`k0::Tenants::triple`].

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};

use crate::cubic::k2::split;
use crate::cubic::{k0, k1};
use crate::derivative;
use crate::home;
use crate::orbital_pairs::Pairs;
use crate::third_derivative::{self, Rotations};

/// The GPU the operators and the walk's outputs live on.
const GPU0: usize = 0;
/// The one root's weight: the state-specific cubic.
const ROOT: [f64; 1] = [1.0];

/// The `(device, pinned)` bytes of the ERI buffer [`k1`](k1()) and
/// [`k0`](k0())'s manager calls take at their least, at `n_mo` orbitals:
/// the operator's transform of C by C ([`EriManager::transform_least`])
/// and the walk's derivative transform
/// ([`EriManager::transform_derivative_least`]), both at `(n_mo, n_mo)`.
/// What the `eri` step makes the buffer at for a plan that calls them.
///
/// ```
/// use fb_integrals::df_eri::{EriDims, EriManager};
/// use fb_mcscf::df_cubic::k10_least;
///
/// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
/// let place = |stamp: fb_basis::BasisStamp| {
///     stamp.primitive_normalized().place(&molecule).unwrap()
/// };
/// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
/// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
/// let dims = EriDims::count(&basis, Some(&aux));
/// let least = k10_least(&dims, &aux, 14);
/// assert!(least.0 >= EriManager::transform_least(&dims, (14, 14)).0);
/// ```
#[must_use]
pub fn k10_least(dims: &EriDims, aux: &BasisSet, n_mo: usize) -> (usize, usize) {
    let (a, b) = (
        EriManager::transform_least(dims, (n_mo, n_mo)),
        EriManager::transform_derivative_least(dims, aux, (n_mo, n_mo)),
    );
    (a.0.max(b.0), a.1.max(b.1))
}

/// What [`K10Spans::new`] lays out for: `n_ao`, `n_aux`, the atoms and a
/// column's doubles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    n: usize,
    q: usize,
    atoms: usize,
    size: usize,
}

/// [`k1`](k1()) and [`k0`](k0())'s scratch on gpu0, one layout for
/// `mem_budget`'s declaration and the body's carving: [`k1::Spans`] at
/// runs of `most` atoms, its operator's ([`third_derivative::Spans`]) and
/// its walk's ([`derivative::Spans`]); [`k0::Spans`] at `3 n_atom`
/// columns; then λ on the device, and pinned λ's upload and the products
/// `P[z, x, y]`, `(3 n_atom)³`. A caller's own tenants go past
/// [`Self::bytes`].
pub struct K10Spans {
    shape: Shape,
    bytes: (usize, usize),
    products: k1::Spans,
    operator: third_derivative::Spans,
    walk: derivative::Spans,
    triple: k0::Spans,
    lambda: Span<f64>,
    h_lambda: Span<f64>,
    h_products: Span<f64>,
}

/// [`K10Spans`] carved for one body ([`K10Spans::carve`]).
pub struct K10Tenants<'a> {
    shape: Shape,
    products: k1::Tenants<'a>,
    operator: third_derivative::Tenants<'a>,
    walk: derivative::Tenants<'a>,
    triple: k0::Tenants<'a>,
    lambda: DeviceScratch<'a, f64>,
    h_lambda: Option<PinnedScratch<'a, f64>>,
    h_products: PinnedScratch<'a, f64>,
}

impl K10Spans {
    /// The layout for `n_atom` atoms at `(n_mo, n_core, n_act)` orbitals
    /// of the manager of `dims` and the root's strings `sets`, the walk in
    /// runs of at most `most` atoms, the next tenants of `device` and
    /// `pinned` on gpu0: the step's `mem_budget` declares [`Self::bytes`]
    /// there.
    ///
    /// # Errors
    /// The operators' and [`SigmaSpans::new`]'s, for spaces past `n_mo`
    /// or pairs past a 32-bit index.
    #[debug_requires(
        le!(1, most) && le!(most, n_atom),
        "a run is at least one atom and at most every atom"
    )]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: &(StringSet, StringSet),
        most: usize,
    ) -> Result<K10Spans> {
        let n3 = 3 * n_atom;
        let dim = sets.0.count() * sets.1.count();
        let products = k1::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            orbitals,
            (dim, &ROOT),
            most,
        )?;
        let operator = third_derivative::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            (&sets.0, &sets.1),
            orbitals,
            ROOT.len(),
        )?;
        let sizing = SigmaSpans::new(&mut Layout::new(), &sets.0, &sets.1)?;
        let walk = derivative::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            &sizing,
            orbitals,
            (ROOT.len(), most),
        );
        let triple = k0::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            (&sets.0, &sets.1),
            orbitals,
            (ROOT.len(), Rotations::Unequal.slots(&ROOT)),
            n3,
        )?;
        let size = Pairs::new(orbitals.0, orbitals.1, orbitals.2)?.count()
            + dim
            + Rotations::Unequal.slots(&ROOT);
        let mut spans = K10Spans {
            shape: Shape {
                n: dims.n_ao,
                q: dims.n_aux,
                atoms: n_atom,
                size,
            },
            bytes: (0, 0),
            products,
            operator,
            walk,
            triple,
            lambda: device.span(n3 * size),
            h_lambda: pinned.span(n3 * size),
            h_products: pinned.span(n3.pow(3)),
        };
        spans.bytes = (device.bytes(), pinned.bytes());
        Ok(spans)
    }

    /// The `(device, pinned)` bytes on gpu0, the layouts' tenants before
    /// these included.
    #[must_use]
    pub fn bytes(&self) -> (usize, usize) {
        self.bytes
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> K10Tenants<'a> {
        K10Tenants {
            shape: self.shape,
            products: self.products.carve(scratch),
            operator: self.operator.carve(scratch),
            walk: self.walk.carve(scratch),
            triple: self.triple.carve(scratch),
            lambda: scratch.device(GPU0, self.lambda),
            h_lambda: Some(scratch.pinned(GPU0, self.h_lambda)),
            h_products: scratch.pinned(GPU0, self.h_products),
        }
    }
}

/// What [`k1`](k1()) and [`k0`](k0()) read: the method's inputs, the
/// root's point and the Hessian's CP columns.
pub struct K10Inputs<'a> {
    /// The orbital basis and the aux basis, the manager's.
    pub basis: (&'a BasisSet, &'a BasisSet),
    /// h, `n_ao²`, and C, `n_ao × n_mo`, on gpu0.
    pub h_c: (Part<'a, f64>, Part<'a, f64>),
    /// The root on gpu0, `dim` in the full layout.
    pub root: Part<'a, f64>,
    /// Every coordinate's AO S^x, then h^x = T^x + V^x, `3 n_atom n_ao²`
    /// each on the host; [`k0`](k0()) reads neither.
    pub first: (&'a [f64], &'a [f64]),
    /// M¹, the metric's derivative, `3 n_aux²` on gpu0; [`k0`](k0()) does
    /// not read it.
    pub m1: Part<'a, f64>,
    /// λ^x, the Hessian's CP columns in the operator's layout (the packed
    /// pairs, then the root's CI part), one column a coordinate.
    pub lambda: &'a [f64],
}

/// The group k = 1 (the module's) added into `into`, on gpu0 under the
/// manager's lock and every GPU's, `sets` the root's strings on gpu0. The
/// manager is made at a least holding [`k10_least`].
///
/// # Errors
/// The walk's (`Unsupported` for a basis past the derivative kernels,
/// before anything is launched), the operator's, an enqueue's and a
/// read's failure.
///
/// # Panics
/// As [`k1::Tenants::products`]'.
#[debug_requires(
    eq!(tenants.shape.n, dims.n_ao)
        && eq!(tenants.shape.q, dims.n_aux)
        && eq!(tenants.shape.atoms, input.basis.0.natoms() as usize),
    "the spans were laid out for this manager and molecule"
)]
#[debug_requires(
    eq!(input.first.0.len(), 3 * tenants.shape.atoms * dims.n_ao * dims.n_ao)
        && eq!(input.first.1.len(), input.first.0.len())
        && eq!(input.m1.len(), 3 * dims.n_aux * dims.n_aux),
    "S^x and h^x are every coordinate's AO blocks, M¹ 3 n_aux²"
)]
#[debug_requires(
    eq!(input.lambda.len(), 3 * tenants.shape.atoms * tenants.shape.size)
        && eq!(into.len(), (3 * tenants.shape.atoms).pow(3)),
    "λ^x is a column a coordinate and the accumulator (3 n_atom)³"
)]
#[track_caller]
pub fn k1(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (tenants, sets): (
        &mut K10Tenants<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    input: &K10Inputs<'_>,
    into: &mut [f64],
) -> Status {
    let K10Inputs {
        basis,
        h_c: (h, c),
        root,
        first,
        m1,
        lambda,
    } = *input;
    let K10Tenants {
        shape,
        products,
        operator,
        walk,
        h_products,
        ..
    } = tenants;
    let n3 = 3 * shape.atoms;
    let block = n3 * n3;
    let p = &mut h_products[..n3 * block];
    products.products(
        manager,
        (dims, basis),
        held,
        (walk, operator),
        (c, h),
        (sets, root, &ROOT),
        (first, m1),
        (lambda, lambda, None),
        p,
    )?;
    for (z, exy) in p.chunks_exact(block).enumerate() {
        split(z, exy, into);
    }
    Ok(())
}

/// The group k = 0 (the module's) added into `into`, on gpu0 under the
/// manager's lock and every GPU's, `sets` the root's strings on gpu0; of
/// `input`'s first derivatives it reads none. The manager is made at a
/// least holding [`k10_least`].
///
/// # Errors
/// The operator's, an enqueue's, a gemm's or a read's failure.
///
/// # Panics
/// As [`k0::Tenants::triple`]'s. If an earlier upload through the tenants
/// failed, which took its host end with it.
#[debug_requires(
    eq!(tenants.shape.n, dims.n_ao) && eq!(tenants.shape.q, dims.n_aux),
    "the spans were laid out for this manager"
)]
#[debug_requires(
    eq!(input.lambda.len(), 3 * tenants.shape.atoms * tenants.shape.size)
        && eq!(into.len(), (3 * tenants.shape.atoms).pow(3)),
    "λ^x is a column a coordinate and the accumulator (3 n_atom)³"
)]
#[track_caller]
pub fn k0(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (tenants, sets): (
        &mut K10Tenants<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    input: &K10Inputs<'_>,
    into: &mut [f64],
) -> Status {
    let K10Inputs {
        basis: (basis, _),
        h_c: (h, c),
        root,
        lambda,
        ..
    } = *input;
    let K10Tenants {
        triple,
        lambda: device,
        h_lambda,
        ..
    } = tenants;
    let len = lambda.len();
    let mut io = home(h_lambda, "λ's upload");
    io[..len].copy_from_slice(lambda);
    io = turn_read!(held.gpu(GPU0).stream().upload(device, io)?)?;
    *h_lambda = Some(io);
    triple.triple(
        manager,
        (dims, basis),
        held,
        (c, h),
        sets,
        (root, &ROOT, Rotations::Unequal),
        part(device, 0, len),
        into,
    )
}
