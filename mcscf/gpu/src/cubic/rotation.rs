//! Computes the terms of eq. elim (`docs/casscf_cubic.md`, "Root
//! rotations"): root I's eigenvalue of the equal-weight block's matrix ℍ to
//! third order, from the first-order eigenvectors φ^x_Is.
//!
//! The two sums over the six orderings ([`sums`]), on the host,
//!
//! ```text
//! block:      Σ_perm Σ_{s,s′≠I} φ^x_Is ℍ^y_ss′ φ^z_Is′
//! diagonal:  −Σ_perm ℍ^x_II Σ_{s≠I} φ^y_Is φ^z_Is
//! ```
//!
//! s and s′ over the roots whose pair with I is eliminated, ℍ^x and φ^x
//! [`Block`](crate::root_rotation::Block)'s. Each is `(3 n_atom)³` at
//! `(x 3 n_atom + y) 3 n_atom + z`, symmetric in (x, y, z) by its sum.
//! Only their total is invariant to a shift of ℍ^x's diagonal: the block's
//! leaves out V_nn^x, so each apart is the harness's less that shift's
//! share, and the total is the harness's.
//!
//! **The second-order term** ([`second`]), `Σ_(xy|z) 2 Σ_s φ^z_Is ℍ^xy_Is`,
//! by the page's route: φ^z goes into one column ϑ^z a coordinate, root
//! I turned along c_s by Θ_Is = φ^z_Is ([`Rotations::Every`]'s slots at
//! root I's one-hot weights, no orbital or CI part), and the term is eq.
//! d3's second line along ϑ^z,
//!
//! ```text
//! 2 Σ_s φ^z_Is ℍ^xy_Is = e^xy[∂_λ 𝔡_I·ϑ^z] + ϑ^z·𝒜_I^x λ^y + ϑ^z·𝒜_I^y λ^x + 𝒯_I(ϑ^z, λ^x, λ^y)
//! ```
//!
//! | Piece | By |
//! |---|---|
//! | e^xy at the rotation's density, K = 0 on root I's RDMs, its transition RDMs and F^\[x\]_T | [`sa_terms::Tenants::z_c`] at ϑ^z, then [`k2::Tenants::build`] at [`FirstOrder::rotation`], weights (1, 1) |
//! | the two products ϑ^z·𝒜_I^x λ^y | [`k1::Tenants::products`] at a = ϑ, b = λ |
//! | 𝒯_I(ϑ^z, λ^x, λ^y) | [`k0::Tenants::slotted`], the slot at ϑ |
//!
//! each coordinate's `n × n` added at its three splits ([`k2::split`]).
//!
//! **The relaxed coupling's second order** ([`coupling`]), ℍ^xy_Is of each
//! eliminated pair (I, s) apart, for the pair bound's χ: eq. d3's second
//! line at the pair's transition density, ω = 0 ("Root rotations"), the
//! same three pieces at one column ϑ_s, root I turned along c_s by a unit
//! Θ_Is, whose sum is `2 ℍ^xy_Is`. One pass a pair: one z_c, one explicit
//! pass, one column of products and one operator.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager, Past};
use fb_integrals_host::v_potential_en::PointCharge;

use crate::cubic::densities::FirstOrder;
use crate::cubic::k2::{self, Weighted};
use crate::cubic::{k0, k1};
use crate::derivative::{self, Point};
use crate::orbital_pairs::Pairs;
use crate::sa_terms::{self, Transition};
use crate::third_derivative::{self, Rotations};
use crate::zvector::rotating_pairs;
use crate::{exy, hessian_explicit, home};

/// Adds the two sums (the module's equations) into `(block, diagonal)` for
/// root I `root` of `weights`, from ℍ^x (`coupling`) and φ^x (`phi`) in
/// [`Block`](crate::root_rotation::Block)'s layouts.
///
/// With no eliminated pair holding I both are left as they are.
///
/// ```
/// use fb_mcscf::cubic::rotation::sums;
///
/// // Two equal roots, I = 0, one coordinate: ℍ^x_00 = 2, ℍ^x_11 = 3,
/// // φ^x_01 = ½, so block = 6 · ¼ · 3 and diagonal = −6 · 2 · ¼.
/// let coupling = [2.0, 0.0, 0.0, 3.0];
/// let phi = [0.0, 0.5, 0.0, 0.0];
/// let (mut block, mut diagonal) = ([0.0], [0.0]);
/// sums(&[0.5, 0.5], 0, (&coupling, &phi), (&mut block, &mut diagonal));
/// assert_eq!((block[0], diagonal[0]), (4.5, -3.0));
/// ```
#[debug_requires(lt!(root, weights.len()), "root I is one of the roots")]
#[debug_requires(
    eq!(coupling.len() % weights.len().pow(2), 0) && eq!(phi.len(), coupling.len()),
    "ℍ^x and φ^x are R² a coordinate"
)]
#[debug_requires(
    eq!(block.len(), (coupling.len() / weights.len().pow(2)).pow(3))
        && eq!(diagonal.len(), block.len()),
    "each sum is n³ over ℍ's n coordinates"
)]
pub fn sums(
    weights: &[f64],
    root: usize,
    (coupling, phi): (&[f64], &[f64]),
    (block, diagonal): (&mut [f64], &mut [f64]),
) {
    let r = weights.len();
    let n = coupling.len() / (r * r);
    let pairs = (0..r).flat_map(|low| (low + 1..r).map(move |high| (low, high)));
    let others: Vec<usize> = (pairs.zip(rotating_pairs(weights)))
        .filter_map(
            |((low, high), rotates)| match (rotates, low == root, high == root) {
                (false, true, _) => Some(high),
                (false, _, true) => Some(low),
                _ => None,
            },
        )
        .collect();
    if others.is_empty() {
        return;
    }
    let h = |s: usize, t: usize, x: usize| coupling[s + r * (t + r * x)];
    // φ^x_Is, root I's change along c_s.
    let angle = |s: usize, x: usize| phi[s + r * (root + r * x)];
    // One ordering of each sum, then the six.
    let one = |x: usize, y: usize, z: usize| {
        let (mut b, mut d) = (0.0, 0.0);
        for &s in &others {
            for &t in &others {
                b += angle(s, x) * h(s, t, y) * angle(t, z);
            }
            d -= h(root, root, x) * angle(s, y) * angle(s, z);
        }
        (b, d)
    };
    for x in 0..n {
        for y in 0..n {
            for z in 0..n {
                let orderings = [
                    (x, y, z),
                    (x, z, y),
                    (y, x, z),
                    (y, z, x),
                    (z, x, y),
                    (z, y, x),
                ];
                let (b, d) = (orderings.iter()).fold((0.0, 0.0), |(b, d), &(u, v, w)| {
                    let (bu, du) = one(u, v, w);
                    (b + bu, d + du)
                });
                block[(x * n + y) * n + z] += b;
                diagonal[(x * n + y) * n + z] += d;
            }
        }
    }
}

/// The GPU everything past the manager's passes runs on.
const GPU0: usize = 0;

/// What [`Spans::new`] lays out for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    n: usize,
    m: usize,
    a: usize,
    roots: usize,
    dim: usize,
    count: usize,
    size: usize,
    atoms: usize,
}

/// Holds the layout of the scratch of [`second`] and [`coupling`] on gpu0,
/// the next tenants of the caller's layouts.
///
/// In order: the rotated explicit pass's
/// ([`hessian_explicit::Spans::with_rotation`], first, where its manager's
/// records go), the walk's ([`derivative::Spans`], runs of `most` atoms),
/// the connection's with its rotation ([`exy::Spans`]), [`k2::Spans`], z_c's
/// ([`sa_terms::Spans::with_z`]), [`k1::Spans`] and its operator's
/// ([`third_derivative::Spans`]) and [`k0::Spans`], their columns at
/// [`Rotations::Every`]; then on the device K = 0 (`n_mo²`), ϑ and λ (`3
/// n_atom` columns each); pinned the columns' upload, ϑ, γ_T, Γ_T, F^\[x\]_T
/// and the zero stack along K (`3 n_atom n_mo²` each), the explicit pass's
/// store and partner (`n_aux n_occ n_mo` each), e^xy (`(3 n_atom)²`) and the
/// products (`(3 n_atom)³`). A caller's own tenants go past [`Self::bytes`].
pub struct Spans {
    shape: Shape,
    bytes: (usize, usize),
    explicit: hessian_explicit::Spans,
    walk: derivative::Spans,
    connection: exy::Spans,
    group: k2::Spans,
    terms: sa_terms::Spans,
    products: k1::Spans,
    operator: third_derivative::Spans,
    slotted: k0::Spans,
    kappa: Span<f64>,
    theta: Span<f64>,
    lambda: Span<f64>,
    h_io: Span<f64>,
    h_theta: Span<f64>,
    h_gamma: Span<f64>,
    h_gamma2: Span<f64>,
    h_fock_t: Span<f64>,
    h_fock_k: Span<f64>,
    h_store: Span<f64>,
    h_partner: Span<f64>,
    h_exy: Span<f64>,
    h_products: Span<f64>,
}

/// [`Spans`] carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    explicit: hessian_explicit::Tenants<'a>,
    walk: derivative::Tenants<'a>,
    connection: exy::Tenants<'a>,
    group: k2::Tenants<'a>,
    terms: sa_terms::Tenants<'a>,
    products: k1::Tenants<'a>,
    operator: third_derivative::Tenants<'a>,
    slotted: k0::Tenants<'a>,
    kappa: DeviceScratch<'a, f64>,
    theta: DeviceScratch<'a, f64>,
    lambda: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
    h_theta: PinnedScratch<'a, f64>,
    h_gamma: PinnedScratch<'a, f64>,
    h_gamma2: PinnedScratch<'a, f64>,
    h_fock_t: PinnedScratch<'a, f64>,
    h_fock_k: PinnedScratch<'a, f64>,
    h_store: PinnedScratch<'a, f64>,
    h_partner: PinnedScratch<'a, f64>,
    h_exy: PinnedScratch<'a, f64>,
    h_products: PinnedScratch<'a, f64>,
}

impl Spans {
    /// The layout for `n_atom` atoms at `(n_mo, n_core, n_act)` orbitals of
    /// the manager of `dims`, root I's one-hot `weights` over the roots of
    /// the strings `sets`, the walks in runs of at most `most` atoms, the
    /// next tenants of `device` and `pinned` on gpu0: the manager's passes
    /// start past what those hold, on every GPU. The step's `mem_budget`
    /// declares [`Self::bytes`] on gpu0 and [`Self::others`] on every
    /// other GPU.
    ///
    /// # Errors
    /// [`SigmaSpans::new`]'s, which sizes the walk's tenants, and the
    /// parts' layouts' ([`Pairs::new`]'s).
    #[debug_requires(
        le!(1, most) && le!(most, n_atom) && le!(2, weights.len()),
        "a run is at least one atom and at most every atom, over two roots or more"
    )]
    #[debug_requires(
        fits_i32!((3 * n_atom).checked_mul(3 * n_atom)),
        "(3 n_atom)² is a 32-bit extent"
    )]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        (n_mo, n_core, n_act): (usize, usize, usize),
        sets: (&StringSet, &StringSet),
        weights: &[f64],
        most: usize,
    ) -> Result<Self> {
        let n_roots = weights.len();
        let (n, q, m, a) = (dims.n_ao, dims.n_aux, n_mo, n_act);
        let orbitals = (m, n_core, a);
        let (o, n3) = (n_core + a, 3 * n_atom);
        let count = Pairs::new(m, n_core, a)?.count();
        let dim = sets.0.count() * sets.1.count();
        let slots = Rotations::Every.slots(weights);
        let size = count + dim * n_roots + slots;
        let start: Past = (device.bytes(), pinned.bytes()).into();
        let explicit =
            hessian_explicit::Spans::past(start, dims, n_atom, orbitals, most).with_rotation();
        let _: Span<u8> = device.span(explicit.gpu0().0 - start.device);
        let _: Span<u8> = pinned.span(explicit.gpu0().1 - start.pinned);
        let layouts = (&mut *device, &mut *pinned);
        let sizing = SigmaSpans::new(&mut Layout::new(), sets.0, sets.1)?;
        let walk = derivative::Spans::new(
            (&mut *layouts.0, &mut *layouts.1),
            dims,
            &sizing,
            orbitals,
            (n_roots, most),
        );
        let connection = exy::Spans::new(
            (&mut *layouts.0, &mut *layouts.1),
            dims,
            n_atom,
            orbitals,
            most,
        )
        .with_rotation(&mut *layouts.0);
        let group = k2::Spans::new((&mut *layouts.0, &mut *layouts.1), dims, n_atom, orbitals);
        let terms = sa_terms::Spans::with_rotations(
            (&mut *layouts.0, &mut *layouts.1),
            dims,
            orbitals,
            (dim, weights),
            (most, 0),
            Rotations::Every,
        )?
        .with_z((&mut *layouts.0, &mut *layouts.1), n_atom);
        let products = k1::Spans::with_rotations(
            (&mut *layouts.0, &mut *layouts.1),
            dims,
            orbitals,
            (dim, weights),
            most,
            Rotations::Every,
        )?;
        let operator = third_derivative::Spans::new(
            (&mut *layouts.0, &mut *layouts.1),
            dims,
            sets,
            orbitals,
            n_roots,
        )?;
        let slotted = k0::Spans::new(
            (&mut *layouts.0, &mut *layouts.1),
            dims,
            sets,
            orbitals,
            (n_roots, slots),
            n3,
        )?;
        let mut spans = Self {
            shape: Shape {
                n,
                m,
                a,
                roots: n_roots,
                dim,
                count,
                size,
                atoms: n_atom,
            },
            bytes: (0, 0),
            explicit,
            walk,
            connection,
            group,
            terms,
            products,
            operator,
            slotted,
            kappa: device.span(m * m),
            theta: device.span(n3 * size),
            lambda: device.span(n3 * size),
            h_io: pinned.span(n3 * size),
            h_theta: pinned.span(n3 * size),
            h_gamma: pinned.span(a * a),
            h_gamma2: pinned.span(a.pow(4)),
            h_fock_t: pinned.span(n3 * m * m),
            h_fock_k: pinned.span(n3 * m * m),
            h_store: pinned.span(q * o * m),
            h_partner: pinned.span(q * o * m),
            h_exy: pinned.span(n3 * n3),
            h_products: pinned.span(n3.pow(3)),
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
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        let pin = |span| scratch.pinned(GPU0, span);
        Tenants {
            shape: self.shape,
            explicit: self.explicit.carve(scratch),
            walk: self.walk.carve(scratch),
            connection: self.connection.carve(scratch),
            group: self.group.carve(scratch),
            terms: self.terms.carve(scratch),
            products: self.products.carve(scratch),
            operator: self.operator.carve(scratch),
            slotted: self.slotted.carve(scratch),
            kappa: dev(self.kappa),
            theta: dev(self.theta),
            lambda: dev(self.lambda),
            h_io: Some(pin(self.h_io)),
            h_theta: pin(self.h_theta),
            h_gamma: pin(self.h_gamma),
            h_gamma2: pin(self.h_gamma2),
            h_fock_t: pin(self.h_fock_t),
            h_fock_k: pin(self.h_fock_k),
            h_store: pin(self.h_store),
            h_partner: pin(self.h_partner),
            h_exy: pin(self.h_exy),
            h_products: pin(self.h_products),
        }
    }
}

/// What [`second`] and [`coupling`] read: the method's inputs, root I's
/// point, the Hessian's CP columns and the block's angles.
pub struct Inputs<'a> {
    /// The orbital basis and the aux basis, the manager's.
    pub basis: (&'a BasisSet, &'a BasisSet),
    /// The nuclei's charges.
    pub charges: &'a [PointCharge],
    /// Root I's point on gpu0: every root, at I's one-hot weights.
    pub point: &'a Point<'a>,
    /// Root I.
    pub root: usize,
    /// The core energy and the active-space integrals at the point.
    pub active: (f64, &'a ActiveSpaceInto<'a>),
    /// Root I's γ (`n_act²`) and Γ (`n_act⁴`) on the host, the density's
    /// base.
    pub rdms: (&'a [f64], &'a [f64]),
    /// The metric `(P|Q)` and M¹ on gpu0, `n_aux²` and `3 n_aux²`.
    pub fit: (Part<'a, f64>, Part<'a, f64>),
    /// Every coordinate's AO S^x, then h^x = T^x + V^x, `3 n_atom n_ao²`
    /// each on the host.
    pub first: (&'a [f64], &'a [f64]),
    /// λ^x in the operator's layout at the point's weights and
    /// [`Rotations::Every`], a zero Θ at each pair the average's layout
    /// leaves out, one column a coordinate.
    pub lambda: &'a [f64],
    /// φ^x in [`Block`](crate::root_rotation::Block)'s layout, `n_roots²`
    /// a coordinate, zero off the eliminated pairs; [`coupling`] reads none.
    pub phi: &'a [f64],
}

/// The scratch and the roots' CI tables [`second`] and [`coupling`] run on.
struct Tables<'a, 't, 's, 'd> {
    tenants: &'a mut Tenants<'t>,
    sigma: &'a mut Sigma<'s>,
    sets: (&'a DeviceStringSet<'d>, &'a DeviceStringSet<'d>),
}

/// Fills the host's ϑ^z columns from φ^z, one a coordinate.
///
/// Θ at pair (I, s), c_low gaining Θ c_high, so +φ^z_Is when I < s and
/// −φ^z_Is when I > s; no orbital or CI part.
fn angle_columns(tenants: &mut Tenants<'_>, input: &Inputs<'_>) {
    let Shape {
        roots: r,
        dim,
        count,
        size,
        atoms,
        ..
    } = tenants.shape;
    let (root, phi, n3) = (input.root, input.phi, 3 * atoms);
    let columns = &mut tenants.h_theta[..];
    columns.fill(0.0);
    let pairs = (0..r).flat_map(|low| (low + 1..r).map(move |high| (low, high)));
    for (slot, (low, high)) in pairs.enumerate() {
        let (other, sign) = match (low == root, high == root) {
            (true, _) => (high, 1.0),
            (_, true) => (low, -1.0),
            _ => continue,
        };
        for z in 0..n3 {
            columns[z * size + count + dim * r + slot] = sign * phi[other + r * (root + r * z)];
        }
    }
}

/// Fills the host's first ϑ column with the unit Θ `sign` at the root
/// pair `slot`.
fn unit_column(tenants: &mut Tenants<'_>, slot: usize, sign: f64) {
    let Shape {
        roots: r,
        dim,
        count,
        size,
        ..
    } = tenants.shape;
    let column = &mut tenants.h_theta[..size];
    column.fill(0.0);
    column[count + dim * r + slot] = sign;
}

/// Uploads the first `len` of the host's ϑ columns to gpu0, through the
/// upload's host end, `what` in its message.
fn theta_upload(
    held: &mut Held<'_>,
    tenants: &mut Tenants<'_>,
    len: usize,
    what: &'static str,
) -> Status {
    let Tenants {
        theta,
        h_io,
        h_theta,
        ..
    } = tenants;
    let mut io = home(h_io, what);
    io[..len].copy_from_slice(&h_theta[..len]);
    io = turn_read!(
        held.gpu(GPU0)
            .stream()
            .upload(&mut part_mut(&mut *theta, 0, len), io)?
    )?;
    *h_io = Some(io);
    Ok(())
}

/// Uploads λ^x to gpu0 and zeroes K there and the host's stack along K.
fn point_columns(held: &mut Held<'_>, tenants: &mut Tenants<'_>, lambda: &[f64]) -> Status {
    let Shape { m, size, atoms, .. } = tenants.shape;
    let (m2, n3) = (m * m, 3 * atoms);
    let Tenants {
        kappa,
        lambda: lambda_d,
        h_io,
        h_fock_k,
        ..
    } = tenants;
    let mut io = home(h_io, "columns' upload");
    io[..n3 * size].copy_from_slice(lambda);
    io = turn_read!(
        held.gpu(GPU0)
            .stream()
            .upload(&mut part_mut(&mut *lambda_d, 0, n3 * size), io)?
    )?;
    *h_io = Some(io);
    held.gpu(GPU0)
        .stream()
        .zero(&mut part_mut(&mut *kappa, 0, m2))?;
    h_fock_k.fill(0.0);
    Ok(())
}

/// Writes e^xy at the density of the host's ϑ columns' range `column`,
/// one column, into the tenants' e^xy: z_c at the column's own layout,
/// then the group k = 2 at its rotation.
fn exy_at(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    tables: &mut Tables<'_, '_, '_, '_>,
    input: &Inputs<'_>,
    column: Range<usize>,
) -> Status {
    let Inputs {
        basis: bases,
        charges,
        point,
        active,
        rdms,
        fit,
        first: (s_x, h_x),
        ..
    } = *input;
    let Tables {
        tenants,
        sigma,
        sets,
    } = tables;
    let m2 = tenants.shape.m * tenants.shape.m;
    let Tenants {
        explicit,
        walk,
        connection,
        group,
        terms,
        kappa,
        h_theta,
        h_gamma,
        h_gamma2,
        h_fock_t,
        h_fock_k,
        h_store,
        h_partner,
        h_exy,
        ..
    } = &mut **tenants;
    let kappa_z = part(&*kappa, 0, m2);
    terms.z_c(
        manager,
        (dims, bases),
        held,
        (&mut *walk, &mut **sigma, *sets),
        (s_x, h_x),
        fit.1,
        point,
        active,
        &h_theta[column],
        Transition {
            gamma: &mut h_gamma[..],
            gamma2: &mut h_gamma2[..],
            fock: &mut h_fock_t[..],
        },
    )?;
    let rotation = Weighted {
        density: FirstOrder::rotation(point.c, kappa_z, rdms, (&h_gamma[..], &h_gamma2[..])),
        fock: (&h_fock_k[..], &h_fock_t[..]),
        weights: (1.0, 1.0),
    };
    group.build(
        manager,
        (dims, bases),
        held,
        (&mut *explicit, &mut *connection),
        (point.h, s_x, charges),
        fit,
        (&mut h_store[..], &mut h_partner[..]),
        &[rotation],
        &mut h_exy[..],
    )
}

/// Writes the products `ϑ·𝒜_I^x λ^y` of the host's ϑ columns' range
/// `columns` into the tenants' products, `(3 n_atom)²` a column.
fn products_at(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    tables: &mut Tables<'_, '_, '_, '_>,
    input: &Inputs<'_>,
    columns: Range<usize>,
) -> Status {
    let Inputs {
        basis: bases,
        point,
        fit,
        first: (s_x, h_x),
        lambda,
        ..
    } = *input;
    let n3 = 3 * tables.tenants.shape.atoms;
    let len = columns.len() / tables.tenants.shape.size * n3 * n3;
    let Tenants {
        walk,
        products,
        operator,
        h_theta,
        h_products,
        ..
    } = &mut *tables.tenants;
    products.products(
        manager,
        (dims, bases),
        held,
        (&mut *walk, &mut *operator),
        (point.c, point.h),
        (tables.sets, point.roots, point.weights),
        ((s_x, h_x), fit.1),
        (&h_theta[columns], lambda, None),
        &mut h_products[..len],
    )
}

/// Adds `ϑ^z·𝒜_I^x λ^y + ϑ^z·𝒜_I^y λ^x`, `P[x, z, y] + P[y, z, x]`, of
/// every ϑ^z into `into`.
fn product_terms(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    tables: &mut Tables<'_, '_, '_, '_>,
    input: &Inputs<'_>,
    into: &mut [f64],
) -> Status {
    let n3 = 3 * tables.tenants.shape.atoms;
    let size = tables.tenants.shape.size;
    products_at(manager, dims, held, tables, input, 0..n3 * size)?;
    let Tenants {
        h_exy, h_products, ..
    } = &mut *tables.tenants;
    let p = |w: usize, i: usize, j: usize| h_products[(w * n3 + i) * n3 + j];
    for z in 0..n3 {
        for x in 0..n3 {
            for y in 0..n3 {
                h_exy[x * n3 + y] = p(x, z, y) + p(y, z, x);
            }
        }
        k2::split(z, h_exy, into);
    }
    Ok(())
}

/// Adds `𝒯_I(ϑ_s, λ^x, λ^y)` at the device's first ϑ column onto the
/// tenants' e^xy.
fn pencils_add(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    tables: &mut Tables<'_, '_, '_, '_>,
    input: &Inputs<'_>,
) -> Status {
    let (bases, point) = (input.basis, input.point);
    let Shape { size, atoms, .. } = tables.tenants.shape;
    let n3 = 3 * atoms;
    let Tenants {
        slotted,
        theta,
        lambda: lambda_d,
        h_exy,
        ..
    } = &mut *tables.tenants;
    let exy = &mut h_exy[..n3 * n3];
    slotted.pencils(
        held,
        k0::Pencils {
            manager,
            dims,
            basis: bases.0,
            c: point.c,
            h: point.h,
            alpha: tables.sets.0,
            beta: tables.sets.1,
            roots: point.roots,
            weights: point.weights,
            rotations: Rotations::Every,
            slot: part(&*theta, 0, size),
            columns: 0..1,
            lambda: part(&*lambda_d, 0, n3 * size),
            upper: false,
        },
        |_, dots| exy.iter_mut().zip(dots).for_each(|(e, t)| *e += t),
    )
}

/// Adds the second-order term (the module's) into `into`, the `(3 n_atom)³`
/// accumulator at `(x 3 n_atom + y) 3 n_atom + z`.
///
/// On gpu0 under the manager's lock and every GPU's, `sigma` and `sets` the
/// roots' CI tables. The manager is made at a least holding
/// [`df_cubic::k2_least`](crate::df_cubic::k2_least)'s calls and
/// [`EriManager::transform_least`] and
/// [`EriManager::transform_derivative_least`] at `(n_mo, n_mo)`.
///
/// # Errors
/// The passes' (`Unsupported` for a basis past the derivative kernels,
/// before anything is launched), an enqueue's and a read's.
///
/// # Panics
/// As the passes'. If an earlier read through the tenants failed, which
/// took its host end with it.
#[debug_requires(
    eq!(tenants.shape.n, dims.n_ao) && eq!(tenants.shape.atoms, input.basis.0.natoms() as usize),
    "the spans were laid out for this manager and molecule"
)]
#[debug_requires(
    eq!(input.point.weights.len(), tenants.shape.roots)
        && lt!(input.root, tenants.shape.roots)
        && eq!(input.point.weights[input.root], 1.0)
        && eq!(input.rdms.0.len(), tenants.shape.a.pow(2))
        && eq!(input.rdms.1.len(), tenants.shape.a.pow(4)),
    "the point is root I's one-hot weights over the spans' roots, γ n_act² and Γ n_act⁴"
)]
#[debug_requires(
    eq!(input.first.0.len(), 3 * tenants.shape.atoms * dims.n_ao * dims.n_ao)
        && eq!(input.first.1.len(), input.first.0.len()),
    "S^x and h^x are every coordinate's AO blocks"
)]
#[debug_requires(
    eq!(input.lambda.len(), 3 * tenants.shape.atoms * tenants.shape.size)
        && eq!(input.phi.len(), 3 * tenants.shape.atoms * tenants.shape.roots.pow(2))
        && eq!(into.len(), (3 * tenants.shape.atoms).pow(3)),
    "λ^x is a column a coordinate, φ^x R² a coordinate and the accumulator (3 n_atom)³"
)]
#[track_caller]
#[expect(
    clippy::float_cmp,
    reason = "the contract asks the literal weight 1.0 of the one-hot root"
)]
pub fn second(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (tenants, sigma, sets): (
        &mut Tenants<'_>,
        &mut Sigma<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    input: &Inputs<'_>,
    into: &mut [f64],
) -> Status {
    let (n3, size) = (3 * tenants.shape.atoms, tenants.shape.size);
    let mut tables = Tables {
        tenants,
        sigma,
        sets,
    };
    angle_columns(tables.tenants, input);
    theta_upload(held, tables.tenants, n3 * size, "columns' upload")?;
    point_columns(held, tables.tenants, input.lambda)?;

    // e^xy at each ϑ^z's density, z_c at the columns' own layout.
    for z in 0..n3 {
        exy_at(
            manager,
            dims,
            held,
            &mut tables,
            input,
            z * size..(z + 1) * size,
        )?;
        k2::split(z, &tables.tenants.h_exy, into);
    }

    product_terms(manager, dims, held, &mut tables, input, into)?;

    // 𝒯_I(ϑ^z, λ^x, λ^y).
    let point = input.point;
    let Tenants {
        slotted,
        theta,
        lambda: lambda_d,
        ..
    } = tables.tenants;
    slotted.slotted(
        manager,
        (dims, input.basis.0),
        held,
        (point.c, point.h),
        tables.sets,
        (point.roots, point.weights, Rotations::Every),
        (part(&*theta, 0, n3 * size), part(&*lambda_d, 0, n3 * size)),
        0..n3,
        into,
    )
}

/// Writes ℍ^xy_Is (the module's) into `into` at each root s whose pair with
/// I is eliminated.
///
/// `into` is `n_roots (3 n_atom)²` at `(s 3 n_atom + x) 3 n_atom + y`. The
/// pairs are eliminated at the average's `weights` ([`rotating_pairs`]'
/// rule), and the other rows are left as they are. As [`second`] runs, on
/// its tenants.
///
/// # Errors
/// As [`second`]'s.
///
/// # Panics
/// As [`second`]'s.
#[debug_requires(
    eq!(tenants.shape.n, dims.n_ao) && eq!(tenants.shape.atoms, input.basis.0.natoms() as usize),
    "the spans were laid out for this manager and molecule"
)]
#[debug_requires(
    eq!(input.point.weights.len(), tenants.shape.roots)
        && eq!(weights.len(), tenants.shape.roots)
        && lt!(input.root, tenants.shape.roots)
        && eq!(input.point.weights[input.root], 1.0)
        && eq!(input.rdms.0.len(), tenants.shape.a.pow(2))
        && eq!(input.rdms.1.len(), tenants.shape.a.pow(4)),
    "the point is root I's one-hot weights over the spans' roots, the average's weights as many, \
     γ n_act² and Γ n_act⁴"
)]
#[debug_requires(
    eq!(input.first.0.len(), 3 * tenants.shape.atoms * dims.n_ao * dims.n_ao)
        && eq!(input.first.1.len(), input.first.0.len()),
    "S^x and h^x are every coordinate's AO blocks"
)]
#[debug_requires(
    eq!(input.lambda.len(), 3 * tenants.shape.atoms * tenants.shape.size)
        && eq!(into.len(), tenants.shape.roots * (3 * tenants.shape.atoms).pow(2)),
    "λ^x is a column a coordinate and ℍ^xy (3 n_atom)² a root"
)]
#[track_caller]
#[expect(
    clippy::float_cmp,
    reason = "the contract asks the literal weight 1.0 of the one-hot root"
)]
pub fn coupling(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (tenants, sigma, sets): (
        &mut Tenants<'_>,
        &mut Sigma<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    (input, weights): (&Inputs<'_>, &[f64]),
    into: &mut [f64],
) -> Status {
    let (n3, size, r) = (
        3 * tenants.shape.atoms,
        tenants.shape.size,
        tenants.shape.roots,
    );
    let root = input.root;
    let mut tables = Tables {
        tenants,
        sigma,
        sets,
    };
    point_columns(held, tables.tenants, input.lambda)?;
    let pairs = (0..r).flat_map(|low| (low + 1..r).map(move |high| (low, high)));
    for (slot, ((low, high), rotates)) in pairs.zip(rotating_pairs(weights)).enumerate() {
        // ϑ_s: a unit Θ at pair (I, s), signed as `second`'s columns.
        let (other, sign) = match (rotates, low == root, high == root) {
            (false, true, _) => (high, 1.0),
            (false, _, true) => (low, -1.0),
            _ => continue,
        };
        unit_column(tables.tenants, slot, sign);
        theta_upload(held, tables.tenants, size, "column's upload")?;
        // e^xy at ϑ_s's density.
        exy_at(manager, dims, held, &mut tables, input, 0..size)?;
        // 𝒯_I(ϑ_s, λ^x, λ^y), symmetric in (x, y).
        pencils_add(manager, dims, held, &mut tables, input)?;
        // ϑ_s·𝒜_I^x λ^y + ϑ_s·𝒜_I^y λ^x: P[x, 0, y] + P[y, 0, x].
        products_at(manager, dims, held, &mut tables, input, 0..size)?;
        let (exy, p) = (
            &tables.tenants.h_exy[..n3 * n3],
            &tables.tenants.h_products[..n3 * n3],
        );
        let row = &mut into[other * n3 * n3..][..n3 * n3];
        for x in 0..n3 {
            for y in 0..n3 {
                row[x * n3 + y] = 0.5 * (exy[x * n3 + y] + p[x * n3 + y] + p[y * n3 + x]);
            }
        }
    }
    Ok(())
}
