//! `casscf_cubic_response`'s body (`docs/casscf_cubic.md`, "Steps"): the
//! groups k = 2, 1 and 0, [`k2`](k2()) over every coordinate, then
//! [`k1`](k1()) and [`k0`](k0()), each into its own accumulator for
//! `cubic_e2.npy` to `cubic_e0.npy`. The cubic is these three and the
//! `df_cubic` step's [`k3`](super::k3()) (eq. sa: the 2n + 1 form over
//! λ^x, z and z^x, no second-order response).
//!
//! State-specific, [`response`]: no z^x is solved. At root I of a state
//! average whose weights all differ, [`response_averaged`]: the same
//! groups by [`k2_averaged`] and by [`k1`](k1()) and [`k0`](k0()) at z
//! and z^x, z^x the caller's from [`crate::cubic::response::solve`] on the
//! operator λ^x was solved on, and k = 3 is [`k3_averaged`](super::k3_averaged()).
//! With every pair rotating, the operator's layout at the weights is
//! [`Rotations::Every`]'s, the one [`k1`](k1()) and [`k0`](k0()) read.
//!
//! [`k2`](k2()) holds one coordinate's first-order density on the device
//! at a time, so its run is every coordinate; the walks' runs of atoms,
//! `most`, are what a smaller `[eri] mem_per_gpu` narrows.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, lt};
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};

use super::{
    K2Average, K2Inputs, K2Spans, K2Tenants, K10Inputs, K10Spans, K10Tenants, k0, k1, k2,
    k2_averaged, k2_least, k10_least,
};
use crate::third_derivative::Rotations;

/// The `(device, pinned)` bytes of the ERI buffer [`response`]'s manager
/// calls take at their least, at `(n_mo, n_core, n_act)` orbitals over
/// `n_gpus` GPUs: the larger of [`k2_least`] and [`k10_least`].
///
/// ```
/// use fb_integrals::df_eri::EriDims;
/// use fb_mcscf::df_cubic::{k2_least, response_least};
///
/// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
/// let place = |stamp: fb_basis::BasisStamp| {
///     stamp.primitive_normalized().place(&molecule).unwrap()
/// };
/// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
/// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
/// let dims = EriDims::count(&basis, Some(&aux));
/// let least = response_least(&dims, &aux, (14, 1, 4), 1);
/// assert!(least.0 >= k2_least(&dims, &aux, (14, 1, 4), 1).0);
/// ```
#[must_use]
pub fn response_least(
    dims: &EriDims,
    aux: &BasisSet,
    orbitals: (usize, usize, usize),
    n_gpus: usize,
) -> (usize, usize) {
    let (a, b) = (
        k2_least(dims, aux, orbitals, n_gpus),
        k10_least(dims, aux, orbitals.0),
    );
    (a.0.max(b.0), a.1.max(b.1))
}

/// [`response`]'s scratch on gpu0: [`K2Spans`] first, then [`K10Spans`]
/// past it. A caller's own tenants go past [`Self::bytes`], and at an
/// average before [`Self::averaged`]'s too.
pub struct ResponseSpans {
    k2: K2Spans,
    k10: K10Spans,
}

/// [`ResponseSpans`] carved for one body ([`ResponseSpans::carve`]).
pub struct ResponseTenants<'a> {
    k2: K2Tenants<'a>,
    k10: K10Tenants<'a>,
}

impl ResponseSpans {
    /// The layout for `n_atom` atoms at `(n_mo, n_core, n_act)` orbitals of
    /// the manager of `dims` and the root's strings `sets`, the walks in
    /// runs of at most `most` atoms: the step's `mem_budget` declares
    /// [`Self::bytes`] on gpu0 and [`Self::others`] on every other GPU.
    ///
    /// # Errors
    /// [`K2Spans::new`]'s and [`K10Spans::new`]'s.
    pub fn new(
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: &(StringSet, StringSet),
        most: usize,
    ) -> Result<ResponseSpans> {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let k2 = K2Spans::new((dims, n_atom), orbitals, (&sets.0, &sets.1), most)?;
        let _: Span<u8> = device.span(k2.bytes().0);
        let _: Span<u8> = pinned.span(k2.bytes().1);
        ResponseSpans::lay(
            k2,
            (&mut device, &mut pinned),
            (dims, n_atom),
            orbitals,
            sets,
            most,
            None,
        )
    }

    /// [`Self::new`]'s layout at root `root` of a state average at
    /// `weights` over the roots of `sets`, every pair rotating, for
    /// [`response_averaged`], the next tenants of `device` and `pinned` on
    /// gpu0: the step lays its own before them, as z^x's
    /// [`crate::df_hessian::cp_layout`], and declares what the two hold.
    ///
    /// # Errors
    /// [`K2Spans::averaged`]'s and [`K10Spans::new`]'s.
    #[debug_requires(lt!(root, weights.len()), "the root is one of the average's")]
    #[debug_requires(
        eq!(Rotations::Unequal.slots(weights), Rotations::Every.slots(weights)),
        "the weights all differ"
    )]
    pub fn averaged(
        (device, pinned): (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: &(StringSet, StringSet),
        (weights, root): (&[f64], usize),
        most: usize,
    ) -> Result<ResponseSpans> {
        let k2 = K2Spans::averaged(
            (&mut *device, &mut *pinned),
            (dims, n_atom),
            orbitals,
            (&sets.0, &sets.1),
            (weights, root),
            most,
        )?;
        ResponseSpans::lay(
            k2,
            (device, pinned),
            (dims, n_atom),
            orbitals,
            sets,
            most,
            Some((weights, root)),
        )
    }

    /// [`K10Spans`] past `k2` in `layouts`, at `average` as
    /// [`K10Spans::new`] takes it.
    fn lay(
        k2: K2Spans,
        layouts: (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: &(StringSet, StringSet),
        most: usize,
        average: Option<(&[f64], usize)>,
    ) -> Result<ResponseSpans> {
        let k10 = K10Spans::new(layouts, (dims, n_atom), orbitals, sets, most, average)?;
        Ok(ResponseSpans { k2, k10 })
    }

    /// The `(device, pinned)` bytes on gpu0, the manager's tenants included.
    #[must_use]
    pub fn bytes(&self) -> (usize, usize) {
        self.k10.bytes()
    }

    /// The `(device, pinned)` bytes on every other GPU ([`K2Spans::others`]).
    #[must_use]
    pub fn others(&self) -> (usize, usize) {
        self.k2.others()
    }

    /// The tenants carved from `scratch`, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> ResponseTenants<'a> {
        ResponseTenants {
            k2: self.k2.carve(scratch),
            k10: self.k10.carve(scratch),
        }
    }
}

/// The groups k = 2, 1 and 0 (the module's) added into `groups`, each
/// `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z`, on gpu0 under the
/// manager's lock and every GPU's, `sigma` and `sets` the root's CI tables.
/// k = 1 and k = 0 read h, C, the root and M¹ from `input`'s point and fit.
/// The manager is made at a least holding [`response_least`], the spans
/// [`ResponseSpans::new`]'s.
///
/// # Errors
/// [`k2`](k2())'s, [`k1`](k1())'s and [`k0`](k0())'s, `Unsupported` for a
/// basis past the derivative kernels before anything is launched.
///
/// # Panics
/// As [`k2`](k2())'s, [`k1`](k1())'s and [`k0`](k0())'s.
#[track_caller]
pub fn response(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (tenants, sigma, sets): (
        &mut ResponseTenants<'_>,
        &mut Sigma<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    input: &K2Inputs<'_>,
    groups: [&mut [f64]; 3],
) -> Status {
    body(
        manager,
        dims,
        held,
        (tenants, sigma, sets),
        (input, None),
        groups,
    )
}

/// [`response`] at root I of a state average whose weights all differ
/// (the module's), its terms `average`'s, z^x solved by
/// [`crate::cubic::response::solve`]; `sigma` and `sets` the average's
/// CI tables and the spans [`ResponseSpans::averaged`]'s.
///
/// # Errors
/// As [`response`]'s.
///
/// # Panics
/// As [`k2_averaged`]'s, [`k1`](k1())'s and [`k0`](k0())'s.
#[track_caller]
pub fn response_averaged(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (tenants, sigma, sets): (
        &mut ResponseTenants<'_>,
        &mut Sigma<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    (input, average): (&K2Inputs<'_>, &K2Average<'_>),
    groups: [&mut [f64]; 3],
) -> Status {
    body(
        manager,
        dims,
        held,
        (tenants, sigma, sets),
        (input, Some(average)),
        groups,
    )
}

/// [`response`]'s and [`response_averaged`]'s body, `average` the latter's.
#[track_caller]
fn body(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (tenants, sigma, sets): (
        &mut ResponseTenants<'_>,
        &mut Sigma<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    (input, average): (&K2Inputs<'_>, Option<&K2Average<'_>>),
    [e2, e1, e0]: [&mut [f64]; 3],
) -> Status {
    let n3 = 3 * input.basis.0.natoms() as usize;
    let k2_tenants = (&mut tenants.k2, sigma, sets);
    match average {
        None => k2(manager, dims, held, k2_tenants, input, 0..n3, e2)?,
        Some(average) => k2_averaged(manager, dims, held, k2_tenants, input, average, 0..n3, e2)?,
    }
    let operators = K10Inputs {
        basis: input.basis,
        h_c: (input.point.h, input.point.c),
        roots: input.point.roots,
        first: input.first,
        m1: input.fit.1,
        lambda: input.lambda,
        z: average.map(|average| (average.z, average.zx)),
    };
    k1(
        manager,
        dims,
        held,
        (&mut tenants.k10, sets),
        &operators,
        e1,
    )?;
    k0(
        manager,
        dims,
        held,
        (&mut tenants.k10, sets),
        &operators,
        e0,
    )
}
