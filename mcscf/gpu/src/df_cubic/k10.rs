//! `casscf_cubic_response`'s groups k = 1 and k = 0
//! (`docs/casscf_cubic.md`, "A state average's root", "Steps"), each added
//! into a `(3 n_atom)³` accumulator at `(x 3 n_atom + y) 3 n_atom + z`,
//! hartree/bohr³:
//!
//! ```text
//! k = 1   Σ_(xy|z) [ λ^x·(𝒜_I^z + 𝒯^z(z, ·, ·)) λ^y + z^x·A^z λ^y + z^y·A^z λ^x ]
//! k = 0   𝒯_I(λ^x, λ^y, λ^z) + 𝒬(z, λ^x, λ^y, λ^z) + Σ_(xy|z) 𝒯(z^z, λ^x, λ^y)
//! ```
//!
//! over the Hessian's CP columns λ^x on the host, one a coordinate in the
//! operator's layout at [`Rotations::Every`]. State-specific, z = z^x = 0
//! and only the root's terms run, at its one weight. At an average's root
//! the root's terms run at its one-hot weights over every root, and the
//! rest at the average's. k = 1 is [`k1::Tenants::products`] at (a, b) =
//! (λ, λ), at ζ = z, and at (z^x, λ) plus its transpose, each
//! coordinate's block added at its three splits as
//! [`split`](crate::cubic::k2::split) adds it; k = 0 is
//! [`k0::Tenants::triple`], [`k0::Tenants::slotted`] at the slots z^x, and
//! [`ParameterDerivative::value`] at (z, λ^x, λ^y, λ^z), x ≤ y ≤ z, added
//! at each ordering.
//!
//! [`k1_z`] and [`k0_z`] add the terms that carry the multiplier alone, at
//! a caller's z and z^x and no root's own term, over an average's spans at
//! any number of roots, one root of weight 1 included: the NEVPT2 cubic's
//! Z terms and its multiplier term (`docs/nevpt2_cubic.md`, "One root,
//! assembled").

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};

use crate::cubic::{k0, k1};
use crate::fourth_derivative::{ParameterDerivative, ParameterSpans, ParameterTenants};
use crate::orbital_pairs::Pairs;
use crate::third_derivative::{self, Rotations};
use crate::{derivative, home};

/// The GPU the operators and the walk's outputs live on.
const GPU0: usize = 0;
/// Θ's pairs of a column: every pair, so that one layout serves the
/// root's one-hot weights and the average's.
const ROTATIONS: Rotations = Rotations::Every;

/// Returns the `(device, pinned)` bytes of the ERI buffer that the manager
/// calls of [`k1`](k1()) and [`k0`](k0()) need at the least, at `n_mo`
/// orbitals.
///
/// They are the operator's transform of C by C
/// ([`EriManager::transform_least`]) and the walk's derivative transform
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

/// Holds the layout of the scratch of [`k1`](k1()) and [`k0`](k0()) on gpu0,
/// one layout for `mem_budget`'s declaration and the body's carving.
///
/// In order: [`k1::Spans`] at runs of `most` atoms, its operator's
/// ([`third_derivative::Spans`]) and its walk's ([`derivative::Spans`]);
/// [`k0::Spans`] at `3 n_atom` columns; then λ on the device, and pinned λ's
/// upload and the products `P[z, x, y]`, `(3 n_atom)³`. At an average's
/// root, then 𝒬's ([`ParameterSpans`]) and z and z^x on the device. A
/// caller's own tenants go past [`Self::bytes`].
pub struct K10Spans {
    shape: Shape,
    bytes: (usize, usize),
    weights: Vec<f64>,
    one_hot: Vec<f64>,
    average: Option<(ParameterSpans, Span<f64>, Span<f64>)>,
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
    weights: Vec<f64>,
    one_hot: Vec<f64>,
    average: Option<Average<'a>>,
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
    /// of the manager of `dims` and the roots' strings `sets`, the walk in
    /// runs of at most `most` atoms, the next tenants of `device` and
    /// `pinned` on gpu0: the step's `mem_budget` declares [`Self::bytes`]
    /// there. `average` is the average's weights and the root's index in
    /// them, at an average's root (`(&[1.0], 0)` one root's, for
    /// [`k1_z`] and [`k0_z`]); `None`, the state-specific cubic's one root.
    ///
    /// # Errors
    /// The operators' and [`SigmaSpans::new`]'s, for spaces past `n_mo`
    /// or pairs past a 32-bit index.
    #[debug_requires(
        le!(1, most) && le!(most, n_atom),
        "a run is at least one atom and at most every atom"
    )]
    #[debug_requires(
        average.is_none_or(|(w, root)| root < w.len()),
        "the root is one of the average's"
    )]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: &(StringSet, StringSet),
        most: usize,
        average: Option<(&[f64], usize)>,
    ) -> Result<Self> {
        Self::lay(
            (device, pinned),
            (dims, n_atom),
            orbitals,
            sets,
            most,
            (average.unwrap_or((&[1.0], 0)), average.is_some()),
        )
    }

    /// [`Self::new`]'s layout over `n_roots` roots with no average's
    /// tenants, for [`super::mixture`]: its runs take each root's own terms
    /// at its one-hot weights ([`K10Tenants::at_root`]), z = z^x = 0.
    pub(super) fn roots(
        layouts: (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: &(StringSet, StringSet),
        most: usize,
        n_roots: usize,
    ) -> Result<Self> {
        let first: Vec<f64> = (0..n_roots).map(|r| f64::from(u8::from(r == 0))).collect();
        Self::lay(
            layouts,
            (dims, n_atom),
            orbitals,
            sets,
            most,
            ((&first, 0), false),
        )
    }

    /// The two constructors' layout at root `root` of `weights`, the
    /// average's tenants when `averaged`.
    fn lay(
        (device, pinned): (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: &(StringSet, StringSet),
        most: usize,
        ((weights, root), averaged): ((&[f64], usize), bool),
    ) -> Result<Self> {
        let n3 = 3 * n_atom;
        let dim = sets.0.count() * sets.1.count();
        let roots = weights.len();
        let one_hot = (0..roots).map(|r| f64::from(u8::from(r == root))).collect();
        let products = k1::Spans::with_rotations(
            (&mut *device, &mut *pinned),
            dims,
            orbitals,
            (dim, weights),
            most,
            ROTATIONS,
        )?;
        let operator = third_derivative::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            (&sets.0, &sets.1),
            orbitals,
            roots,
        )?;
        let sizing = SigmaSpans::new(&mut Layout::new(), &sets.0, &sets.1)?;
        let walk = derivative::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            &sizing,
            orbitals,
            (roots, most),
        );
        let slots = ROTATIONS.slots(weights);
        let triple = k0::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            (&sets.0, &sets.1),
            orbitals,
            (roots, slots),
            n3,
        )?;
        let size = Pairs::new(orbitals.0, orbitals.1, orbitals.2)?.count() + dim * roots + slots;
        let mut spans = Self {
            shape: Shape {
                n: dims.n_ao,
                q: dims.n_aux,
                atoms: n_atom,
                size,
            },
            bytes: (0, 0),
            weights: weights.to_vec(),
            one_hot,
            average: None,
            products,
            operator,
            walk,
            triple,
            lambda: device.span(n3 * size),
            h_lambda: pinned.span(n3 * size),
            h_products: pinned.span(n3.pow(3)),
        };
        if averaged {
            let fourth = ParameterSpans::new(
                (&mut *device, &mut *pinned),
                dims,
                (&sets.0, &sets.1),
                orbitals,
                roots,
            );
            spans.average = Some((fourth, device.span(size), device.span(n3 * size)));
        }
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
            weights: self.weights,
            one_hot: self.one_hot,
            average: self.average.map(|(fourth, z, zx)| Average {
                fourth: fourth.carve(scratch),
                z: scratch.device(GPU0, z),
                zx: scratch.device(GPU0, zx),
            }),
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

impl K10Tenants<'_> {
    /// The root whose own terms the next runs take, at its one-hot weights.
    #[debug_requires(lt!(root, self.one_hot.len()), "the root is one of the layout's")]
    pub(super) fn at_root(&mut self, root: usize) {
        for (r, w) in self.one_hot.iter_mut().enumerate() {
            *w = f64::from(u8::from(r == root));
        }
    }
}

/// [`K10Tenants`]' at an average's root: 𝒬's, and z and z^x on gpu0.
struct Average<'a> {
    fourth: ParameterTenants<'a>,
    z: DeviceScratch<'a, f64>,
    zx: DeviceScratch<'a, f64>,
}

/// What [`k1`](k1()) and [`k0`](k0()) read: the method's inputs, the
/// point and the Hessian's CP columns.
pub struct K10Inputs<'a> {
    /// The orbital basis and the aux basis, the manager's.
    pub basis: (&'a BasisSet, &'a BasisSet),
    /// h, `n_ao²`, and C, `n_ao × n_mo`, on gpu0.
    pub h_c: (Part<'a, f64>, Part<'a, f64>),
    /// The roots on gpu0, side by side, `dim` each in the full layout:
    /// the one root state-specific, the average's roots at its root.
    pub roots: Part<'a, f64>,
    /// Every coordinate's AO S^x, then h^x = T^x + V^x, `3 n_atom n_ao²`
    /// each on the host; [`k0`](k0()) reads neither.
    pub first: (&'a [f64], &'a [f64]),
    /// M¹, the metric's derivative, `3 n_aux²` on gpu0; [`k0`](k0()) does
    /// not read it.
    pub m1: Part<'a, f64>,
    /// λ^x, the Hessian's CP columns in the operator's layout (the packed
    /// pairs, each root's CI part, then Θ at every pair), one column a
    /// coordinate.
    pub lambda: &'a [f64],
    /// At an average's root, the multiplier z, one column, and z^x, one a
    /// coordinate, in λ^x's layout; `None` state-specific.
    pub z: Option<(&'a [f64], &'a [f64])>,
}

/// Adds the group k = 1 (the module's) into `into` at the entries whose
/// three indices are all in `coordinates`, the others left as they are.
///
/// `into` is the whole tensor at every coordinate's `0..3 n_atom`. It runs
/// on gpu0 under the manager's lock and every GPU's, `sets` the roots'
/// strings on gpu0. It applies the operator along λ^y of the set's
/// coordinates alone, a maximal run of consecutive ones a call. The manager
/// is made at a least holding [`k10_least`].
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
#[debug_requires(
    input.z.is_some() == tenants.average.is_some()
        && input.z.is_none_or(|(z, zx)| {
            z.len() == tenants.shape.size && zx.len() == input.lambda.len()
        }),
    "z and z^x are given at an average's root alone, one column and one a coordinate"
)]
#[debug_requires(
    coordinates.clone().is_sorted_by(|a, b| a < b)
        && coordinates.clone().all(|x| x < 3 * tenants.shape.atoms),
    "the coordinates are increasing and the molecule's"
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
    coordinates: impl Iterator<Item = usize> + Clone,
    into: &mut [f64],
) -> Status {
    one(
        Call {
            manager,
            dims,
            held,
            tenants,
            sets,
            input,
        },
        coordinates,
        into,
        true,
    )
}

/// Computes the z terms of [`k1`](k1()) alone, at the caller's z and z^x
/// over [`K10Spans::new`]'s spans at an average (one root of weight 1
/// included).
///
/// They are `Σ_(xy|z) [λ^x·𝒯^z(z, ·, ·) λ^y + z^x·A^z λ^y + z^y·A^z λ^x]`,
/// no root's own `λ^x·𝒜_I^z λ^y`. An all-zero z or z^x adds nothing and runs
/// no pass, so a caller takes z's terms and z^x's apart.
///
/// # Errors
/// As [`k1`](k1())'s.
///
/// # Panics
/// As [`k1`](k1())'s.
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
#[debug_requires(
    input.z.is_some() == tenants.average.is_some()
        && input.z.is_none_or(|(z, zx)| {
            z.len() == tenants.shape.size && zx.len() == input.lambda.len()
        }),
    "z and z^x are given at an average's root alone, one column and one a coordinate"
)]
#[debug_requires(input.z.is_some(), "z and z^x are the caller's")]
#[track_caller]
pub fn k1_z(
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
    let n = 3 * tenants.shape.atoms;
    one(
        Call {
            manager,
            dims,
            held,
            tenants,
            sets,
            input,
        },
        0..n,
        into,
        false,
    )
}

/// What the entries hand [`one`] and [`zero`]: the manager and its
/// guards, the tenants, the roots' strings and the inputs.
struct Call<'p, 'h, 't, 'd, 'i> {
    manager: &'p EriManager,
    dims: &'p EriDims,
    held: &'p mut Held<'h>,
    tenants: &'p mut K10Tenants<'t>,
    sets: (&'p DeviceStringSet<'d>, &'p DeviceStringSet<'d>),
    input: &'p K10Inputs<'i>,
}

/// [`k1`](k1())'s and [`k1_z`]'s body, the root's own term with `own`.
#[track_caller]
fn one(
    call: Call<'_, '_, '_, '_, '_>,
    coordinates: impl Iterator<Item = usize> + Clone,
    into: &mut [f64],
    own: bool,
) -> Status {
    let (manager, dims, held) = (call.manager, call.dims, call.held);
    let (tenants, sets, input) = (call.tenants, call.sets, call.input);
    let K10Inputs {
        basis,
        h_c: (h, c),
        roots,
        first,
        m1,
        lambda,
        z,
    } = *input;
    let K10Tenants {
        shape,
        weights,
        one_hot,
        products,
        operator,
        walk,
        h_products,
        ..
    } = tenants;
    let n3 = 3 * shape.atoms;
    let block = n3 * n3;
    let p = &mut h_products[..n3 * block];
    // (a, b, ζ, the weights, whether the block takes its transpose).
    let root = (lambda, lambda, None, &one_hot[..], false);
    let average = z.map(|(z, zx)| {
        [
            (lambda, lambda, Some(z), &weights[..], false),
            (zx, lambda, None, &weights[..], true),
        ]
    });
    let nonzero = |column: &[f64]| own || column.iter().any(|&v| v != 0.0);
    for (a, b, zeta, w, transpose) in own
        .then_some(root)
        .into_iter()
        .chain(average.into_iter().flatten())
    {
        // Without the root's own term, an all-zero multiplier's entry is none.
        if !(nonzero(a) && nonzero(b) && zeta.is_none_or(nonzero)) {
            continue;
        }
        // P^z_xy over every x and the set's y, a run of consecutive y a
        // call, each run's `3 n_atom × 3 n_atom × len` past the last.
        let size = a.len() / n3;
        let mut runs = coordinates.clone().peekable();
        let mut past = 0;
        while let Some(start) = runs.next() {
            let mut end = start + 1;
            while runs.next_if_eq(&end).is_some() {
                end += 1;
            }
            let len = n3 * n3 * (end - start);
            products.products(
                manager,
                (dims, basis),
                held,
                (walk, operator),
                (c, h),
                (sets, roots, w),
                (first, m1),
                (a, &b[start * size..end * size], zeta),
                &mut p[past..past + len],
            )?;
            past += len;
        }
        // Its entry (x, y) at a run's offset and width.
        let at = |z: usize, x: usize, y: usize| {
            let (mut offset, mut runs) = (0, coordinates.clone().peekable());
            while let Some(start) = runs.next() {
                let mut end = start + 1;
                while runs.next_if_eq(&end).is_some() {
                    end += 1;
                }
                if (start..end).contains(&y) {
                    let width = end - start;
                    return p[offset + (z * n3 + x) * width + y - start];
                }
                offset += n3 * n3 * (end - start);
            }
            unreachable!("y is in the set")
        };
        for z in coordinates.clone() {
            for x in coordinates.clone() {
                for y in coordinates.clone() {
                    let e = if transpose {
                        at(z, x, y) + at(z, y, x)
                    } else {
                        at(z, x, y)
                    };
                    into[(z * n3 + x) * n3 + y] += e;
                    into[(x * n3 + z) * n3 + y] += e;
                    into[(x * n3 + y) * n3 + z] += e;
                }
            }
        }
    }
    Ok(())
}

/// Adds the group k = 0 (the module's) into `into` at the entries whose
/// three indices are all in `coordinates`, the others left as they are.
///
/// `into` is the whole tensor at every coordinate's `0..3 n_atom`. It runs
/// on gpu0 under the manager's lock and every GPU's, `sets` the roots'
/// strings on gpu0; of `input`'s first derivatives it reads none. It builds
/// one operator a coordinate of the set. The manager is made at a least
/// holding [`k10_least`].
///
/// # Errors
/// The operators', an enqueue's, a gemm's or a read's failure.
///
/// # Panics
/// As [`k0::Tenants::triple`]'s and [`ParameterDerivative::new`]'s. If an
/// earlier upload through the tenants failed, which took its host end
/// with it.
#[debug_requires(
    eq!(tenants.shape.n, dims.n_ao) && eq!(tenants.shape.q, dims.n_aux),
    "the spans were laid out for this manager"
)]
#[debug_requires(
    eq!(input.lambda.len(), 3 * tenants.shape.atoms * tenants.shape.size)
        && eq!(into.len(), (3 * tenants.shape.atoms).pow(3)),
    "λ^x is a column a coordinate and the accumulator (3 n_atom)³"
)]
#[debug_requires(
    input.z.is_some() == tenants.average.is_some()
        && input.z.is_none_or(|(z, zx)| {
            z.len() == tenants.shape.size && zx.len() == input.lambda.len()
        }),
    "z and z^x are given at an average's root alone, one column and one a coordinate"
)]
#[debug_requires(
    coordinates.clone().is_sorted_by(|a, b| a < b)
        && coordinates.clone().all(|x| x < 3 * tenants.shape.atoms),
    "the coordinates are increasing and the molecule's"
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
    coordinates: impl Iterator<Item = usize> + Clone,
    into: &mut [f64],
) -> Status {
    zero(
        Call {
            manager,
            dims,
            held,
            tenants,
            sets,
            input,
        },
        coordinates,
        into,
        true,
    )
}

/// Computes the z terms of [`k0`](k0()) alone, at the caller's z and z^x
/// over [`K10Spans::new`]'s spans at an average (one root of weight 1
/// included).
///
/// They are `𝒬(z, λ^x, λ^y, λ^z) + Σ_(xy|z) 𝒯(z^z, λ^x, λ^y)`, no root's own
/// `𝒯_I(λ^x, λ^y, λ^z)`. An all-zero z or z^x adds nothing and runs no pass.
///
/// # Errors
/// As [`k0`](k0())'s.
///
/// # Panics
/// As [`k0`](k0())'s.
#[debug_requires(
    eq!(tenants.shape.n, dims.n_ao) && eq!(tenants.shape.q, dims.n_aux),
    "the spans were laid out for this manager"
)]
#[debug_requires(
    eq!(input.lambda.len(), 3 * tenants.shape.atoms * tenants.shape.size)
        && eq!(into.len(), (3 * tenants.shape.atoms).pow(3)),
    "λ^x is a column a coordinate and the accumulator (3 n_atom)³"
)]
#[debug_requires(
    input.z.is_some() == tenants.average.is_some()
        && input.z.is_none_or(|(z, zx)| {
            z.len() == tenants.shape.size && zx.len() == input.lambda.len()
        }),
    "z and z^x are given at an average's root alone, one column and one a coordinate"
)]
#[debug_requires(input.z.is_some(), "z and z^x are the caller's")]
#[track_caller]
pub fn k0_z(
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
    let n = 3 * tenants.shape.atoms;
    zero(
        Call {
            manager,
            dims,
            held,
            tenants,
            sets,
            input,
        },
        0..n,
        into,
        false,
    )
}

/// [`k0`](k0())'s and [`k0_z`]'s body, the root's own term with `own`.
#[track_caller]
fn zero(
    call: Call<'_, '_, '_, '_, '_>,
    coordinates: impl Iterator<Item = usize> + Clone,
    into: &mut [f64],
    own: bool,
) -> Status {
    let (manager, dims, held) = (call.manager, call.dims, call.held);
    let (tenants, sets, input) = (call.tenants, call.sets, call.input);
    let K10Inputs {
        basis: (basis, _),
        h_c: (h, c),
        roots,
        lambda,
        z,
        ..
    } = *input;
    let K10Tenants {
        shape,
        weights,
        one_hot,
        average,
        triple,
        lambda: device,
        h_lambda,
        ..
    } = tenants;
    let (len, size) = (lambda.len(), shape.size);
    let n = 3 * shape.atoms;
    stage(held, h_lambda, lambda, device)?;
    if own {
        triple.triple(
            manager,
            (dims, basis),
            held,
            (c, h),
            sets,
            (roots, one_hot, ROTATIONS),
            part(device, 0, len),
            coordinates.clone(),
            into,
        )?;
    }
    let (Some((z, zx)), Some(average)) = (z, average.as_mut()) else {
        return Ok(());
    };
    let nonzero = |column: &[f64]| own || column.iter().any(|&v| v != 0.0);
    stage(held, h_lambda, zx, &mut average.zx)?;
    stage(held, h_lambda, z, &mut average.z)?;
    if nonzero(zx) {
        triple.slotted(
            manager,
            (dims, basis),
            held,
            (c, h),
            sets,
            (roots, weights, ROTATIONS),
            (part(&average.zx, 0, len), part(device, 0, len)),
            coordinates.clone(),
            into,
        )?;
    }
    if !nonzero(z) {
        return Ok(());
    }
    let mut fourth = ParameterDerivative::new(
        manager,
        (dims, basis),
        held,
        (c, h),
        sets,
        (roots, weights, ROTATIONS),
        &mut average.fourth,
    )?;
    let at = |x: usize, y: usize, w: usize| (x * n + y) * n + w;
    let zeta = part(&average.z, 0, size);
    let column = |x: usize| part(device, x * size, size);
    // Without the root's own term, a zero column's values are none.
    let live = |x: usize| nonzero(&lambda[x * size..(x + 1) * size]);
    for x in coordinates.clone() {
        for y in coordinates.clone().filter(|&y| y >= x) {
            for w in coordinates.clone().filter(|&w| w >= y) {
                if !(live(x) && live(y) && live(w)) {
                    continue;
                }
                let q = fourth.value(held, [&zeta, &column(x), &column(y), &column(w)])?;
                let mut orderings = [
                    at(x, y, w),
                    at(x, w, y),
                    at(y, x, w),
                    at(y, w, x),
                    at(w, x, y),
                    at(w, y, x),
                ];
                // A repeated index's orderings coincide: each element once.
                orderings.sort_unstable();
                for (j, &i) in orderings.iter().enumerate() {
                    if j == 0 || orderings[j - 1] != i {
                        into[i] += q;
                    }
                }
            }
        }
    }
    Ok(())
}

/// `host` up to the front of `device` through the pinned staging `io`.
fn stage(
    held: &mut Held<'_>,
    io: &mut Option<PinnedScratch<'_, f64>>,
    host: &[f64],
    device: &mut DeviceScratch<'_, f64>,
) -> Status {
    let mut staging = home(io, "columns' upload");
    staging[..host.len()].copy_from_slice(host);
    staging = turn_read!(
        held.gpu(GPU0)
            .stream()
            .upload(&mut part_mut(device, 0, host.len()), staging)?
    )?;
    *io = Some(staging);
    Ok(())
}
