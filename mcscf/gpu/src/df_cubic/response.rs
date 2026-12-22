//! `casscf_cubic_response`'s state-specific body (`docs/casscf_cubic.md`,
//! "Steps"): no z^x is solved, and the groups k = 2, 1 and 0 are
//! [`k2`](k2()) over every coordinate, then [`k1`](k1()) and
//! [`k0`](k0()), each into its own accumulator for `cubic_e2.npy` to
//! `cubic_e0.npy`. The cubic is these three and the `df_cubic` step's
//! [`k3`](super::k3()).
//!
//! [`k2`](k2()) holds one coordinate's first-order density on the device
//! at a time, so its run is every coordinate; the walks' runs of atoms,
//! `most`, are what a smaller `[eri] mem_per_gpu` narrows.

use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};

use super::{
    K2Inputs, K2Spans, K2Tenants, K10Inputs, K10Spans, K10Tenants, k0, k1, k2, k2_least, k10_least,
};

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
/// past it. A caller's own tenants go past [`Self::bytes`].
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
        let k2 = K2Spans::new((dims, n_atom), orbitals, (&sets.0, &sets.1), most)?;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(k2.bytes().0);
        let _: Span<u8> = pinned.span(k2.bytes().1);
        let k10 = K10Spans::new(
            (&mut device, &mut pinned),
            (dims, n_atom),
            orbitals,
            sets,
            most,
            None,
        )?;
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
/// The manager is made at a least holding [`response_least`].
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
    [e2, e1, e0]: [&mut [f64]; 3],
) -> Status {
    let n3 = 3 * input.basis.0.natoms() as usize;
    k2(
        manager,
        dims,
        held,
        (&mut tenants.k2, sigma, sets),
        input,
        0..n3,
        e2,
    )?;
    let operators = K10Inputs {
        basis: input.basis,
        h_c: (input.point.h, input.point.c),
        roots: input.point.roots,
        first: input.first,
        m1: input.fit.1,
        lambda: input.lambda,
        z: None,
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
