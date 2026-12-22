//! `casscf_cubic_response`'s state-specific group k = 2
//! (`docs/casscf_cubic.md`, "A state average's root", "Steps"):
//! `Σ_(xy|z) e^xy[𝔡^z]`, each coordinate z of a run the caller chooses
//! [`cubic::k2`]'s E_xy at a run of two values,
//!
//! | Value | Density | Weights | F^\[x\] stacks |
//! |---|---|---|---|
//! | ∂_λ 𝔡_I·λ^z | [`FirstOrder::rotation`] at K = λ^z's pairs on the root's RDMs, the transition RDMs of λ^z's CI part | (1, 1) | along K by [`derivative::Tenants::fock_rotated`], at the transition by [`sa_terms::Tenants::z_c`] |
//! | 𝔡_I ∘ τ^z, τ^z = −½ S^z | [`FirstOrder::transformed`] on the root's RDMs | (1, 0) | none: explicit-only |
//!
//! then [`cubic::k2::split`] into the group's `(3 n_atom)³` accumulator.
//! The second value is the moved term `2⟨F[I^(xy)], τ^z⟩` of eq. exyz,
//! which counts here, not in k = 3 (the page's decisions). F^\[x\] along
//! λ^z is recomputed a coordinate at a time, one more walk a z: the
//! Hessian's stacks keep F^\[x\] at the base only.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager};
use fb_integrals_host::v_potential_en::PointCharge;

use crate::cubic::densities::FirstOrder;
use crate::cubic::{self, k2::Weighted};
use crate::derivative::{self, Point};
use crate::orbital_pairs::Pairs;
use crate::sa_terms::{self, Transition};
use crate::{OP_N, OP_T, exy, hessian_explicit, home};

/// The GPU everything past the manager's passes runs on.
const GPU0: usize = 0;
/// The one root's weight: the state-specific cubic.
const ROOT: [f64; 1] = [1.0];

/// The `(device, pinned)` bytes of the ERI buffer [`k2`]'s manager calls
/// take at their least, at `(n_mo, n_core, n_act)` orbitals over `n_gpus`
/// GPUs: the derivative walk's ([`derivative::least`]), z_c's
/// ([`sa_terms::least`]), the connection's ([`exy::least`]) and the
/// rotated explicit pass's ([`hessian_explicit::rotated_least`]). What the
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
    size: usize,
    atoms: usize,
    most: usize,
}

/// [`k2`]'s scratch on gpu0, the first tenants of the step's lease: the
/// rotated explicit pass's ([`hessian_explicit::Spans::with_rotation`],
/// first, where its manager's records go), the walk's with its rotation
/// ([`derivative::Spans`], runs of `most` atoms), the connection's with
/// its rotation ([`exy::Spans`]), [`cubic::k2::Spans`] and z_c's
/// ([`sa_terms::Spans::with_z`]); then on the device λ^z's pairs, K
/// (`n_mo²`), S^z (`n_ao²`), S^z C and τ^z (`n_mo²`); pinned the copies'
/// host end, γ_T, Γ_T, the two F^\[x\] stacks (`3 n_atom n_mo²` each), the
/// explicit pass's store and partner (`n_aux n_occ n_mo` each) and e^xy
/// (`(3 n_atom)²`). A caller's own tenants go past [`Self::bytes`].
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
}

impl K2Spans {
    /// The layout for `n_atom` atoms at `(n_mo, n_core, n_act)` orbitals of
    /// the manager of `dims` and the strings `sets`, the walks in runs of
    /// at most `most` atoms: the step's `mem_budget` declares
    /// [`Self::bytes`] on gpu0 and [`Self::others`] on every other GPU.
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
        (n_mo, n_core, n_act): (usize, usize, usize),
        sets: (&StringSet, &StringSet),
        most: usize,
    ) -> Result<K2Spans> {
        let (n, q, m, a) = (dims.n_ao, dims.n_aux, n_mo, n_act);
        let orbitals = (m, n_core, a);
        let (o, n3) = (n_core + a, 3 * n_atom);
        let count = Pairs::new(m, n_core, a)?.count();
        let dim = sets.0.count() * sets.1.count();
        let explicit = hessian_explicit::Spans::new(dims, n_atom, orbitals, most).with_rotation();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(explicit.gpu0().0);
        let _: Span<u8> = pinned.span(explicit.gpu0().1);
        let sizing = SigmaSpans::new(&mut Layout::new(), sets.0, sets.1)?;
        let walk = derivative::Spans::new(
            (&mut device, &mut pinned),
            dims,
            &sizing,
            orbitals,
            (1, most),
        )
        .with_rotation((&mut device, &mut pinned));
        let connection = exy::Spans::new((&mut device, &mut pinned), dims, n_atom, orbitals, most)
            .with_rotation(&mut device);
        let group = cubic::k2::Spans::new((&mut device, &mut pinned), dims, n_atom, orbitals);
        let terms = sa_terms::Spans::new(
            (&mut device, &mut pinned),
            dims,
            orbitals,
            (dim, &ROOT),
            (most, 0),
        )?
        .with_z((&mut device, &mut pinned), n_atom);
        let mut spans = K2Spans {
            shape: Shape {
                n,
                m,
                nc: n_core,
                a,
                q,
                count,
                size: count + dim,
                atoms: n_atom,
                most,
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
        }
    }
}

/// What [`k2`] reads: the method's inputs, the root's point and the
/// Hessian's CP columns.
pub struct K2Inputs<'a> {
    /// The orbital basis and the aux basis, the manager's.
    pub basis: (&'a BasisSet, &'a BasisSet),
    /// The nuclei's charges.
    pub charges: &'a [PointCharge],
    /// The root's point on gpu0, at the one root's weight.
    pub point: &'a Point<'a>,
    /// The core energy and the active-space integrals at the point.
    pub active: (f64, &'a ActiveSpaceInto<'a>),
    /// The root's γ (`n_act²`) and Γ (`n_act⁴`) on the host, the
    /// densities' base.
    pub rdms: (&'a [f64], &'a [f64]),
    /// The metric `(P|Q)` and M¹ on gpu0, `n_aux²` and `3 n_aux²`.
    pub fit: (Part<'a, f64>, Part<'a, f64>),
    /// Every coordinate's AO S^x, then h^x = T^x + V^x, `3 n_atom n_ao²`
    /// each on the host.
    pub first: (&'a [f64], &'a [f64]),
    /// λ^x, the Hessian's CP columns in the operator's layout (the packed
    /// pairs, then the root's CI part), one column a coordinate.
    pub lambda: &'a [f64],
}

/// The group k = 2 (the module's) of the coordinates `run`, added into
/// `into`, the `(3 n_atom)³` accumulator at `(x 3 n_atom + y) 3 n_atom +
/// z`: runs that cover every coordinate once give the group. On gpu0 under
/// the manager's lock and every GPU's, `sigma` and `sets` the root's CI
/// tables. The manager is made at a least holding [`k2_least`].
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
    eq!(input.point.weights.len(), 1)
        && eq!(input.rdms.0.len(), tenants.shape.a.pow(2))
        && eq!(input.rdms.1.len(), tenants.shape.a.pow(4)),
    "the point is one root's, γ n_act² and Γ n_act⁴"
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
#[allow(
    clippy::too_many_arguments,
    reason = "the manager, the guards, the tenants and the CI, the inputs, the run and the accumulator"
)]
#[allow(
    clippy::too_many_lines,
    reason = "a coordinate's two values, then the group's pass"
)]
#[track_caller]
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
    let Shape {
        n,
        m,
        nc,
        a,
        count,
        size,
        atoms,
        most,
        ..
    } = tenants.shape;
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
        ..
    } = tenants;
    let (n2, m2) = (n * n, m * m);
    let (ni, mi) = (n as i32, m as i32);
    let pairs = Pairs::new(m, nc, a)?;
    for z in run {
        let column = &lambda[z * size..(z + 1) * size];
        // λ^z's transition and F^[x]_T at it.
        terms.z_c(
            manager,
            (dims, bases),
            held,
            (&mut *walk, &mut *sigma, sets),
            (s_x, h_x),
            fit.1,
            point,
            active,
            column,
            Transition {
                gamma: &mut h_gamma[..],
                gamma2: &mut h_gamma2[..],
                fock: &mut h_fock_t[..],
            },
        )?;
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
        let gpu = held.gpu(GPU0);
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            mi,
            ni,
            1.0,
            &part(&*overlap, 0, n2),
            ni,
            &point.c,
            ni,
            0.0,
            &mut part_mut(&mut *half, 0, n * m),
            ni,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            mi,
            ni,
            -0.5,
            &point.c,
            ni,
            &part(&*half, 0, n * m),
            ni,
            0.0,
            &mut part_mut(&mut *tau, 0, m2),
            mi,
        )?;
        // F^[x] along K, a run of atoms at a time.
        let kappa_z = part(&*kappa, 0, m2);
        for start in (0..atoms).step_by(most) {
            let end = (start + most).min(atoms);
            walk.fock_rotated(
                manager,
                (dims, bases),
                held,
                start..end,
                &h_x[3 * start * n2..3 * end * n2],
                fit.1,
                point,
                kappa_z,
                &mut h_fock_k[3 * start * m2..3 * end * m2],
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
        group.build(
            manager,
            (dims, bases),
            held,
            (&mut *explicit, &mut *connection),
            (point.h, s_x, charges),
            fit,
            (&mut h_store[..], &mut h_partner[..]),
            &[rotation, moved],
            &mut h_exy[..],
        )?;
        cubic::k2::split(z, h_exy, into);
    }
    Ok(())
}
