//! Computes a QD state's body's CASSCF side at a fixed symmetric W, in one
//! layout (`docs/nevpt2_cubic.md`, "A QD state", "The κ_oo rows at third
//! order", "One root, assembled").
//!
//! It is the QD sibling of
//! [`one_root::casscf`](super::super::one_root::casscf). The layout,
//! [`Spans`] and [`Tenants`], is here; [`casscf`]'s seven parts are
//! `side`'s and [`zeta_third`], ζ's third share, is `zeta`'s.
//!
//! **One coordinate set**, as `one_root::casscf`'s: every stack it takes
//! is a column a coordinate in the caller's order, and the integral
//! derivatives inside the parts are over the unit Cartesians.

mod side;
mod zeta;

use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_integrals::df_eri::EriDims;
use fb_mcscf::df_cubic::{
    K2Spans, K2Tenants, K10Spans, K10Tenants, ResponseSpans, ResponseTenants,
};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::third_derivative::{self, Rotations};
use fb_mcscf::zeta_terms::{self, k0, third, xx, xx_r, xxl, xyz};
use fb_mcscf::zvector::rotating_pairs;
use fb_mcscf::{derivative, exy, fock, hessian_explicit, sa_terms};

pub use self::side::casscf;
pub(in crate::nevpt2::cubic) use self::side::{Inputs, Parts, casscf_turned};
pub use self::zeta::zeta_third;
use super::super::cas_parts;

/// The GPU the parts run on, the build's.
const GPU0: usize = 0;

/// Holds [`casscf`]'s tenants of the caller's step scratch, all past what
/// the caller's layouts hold.
///
/// They are [`ResponseSpans::mixture`]'s, then [`cas_parts::spans`]' at
/// the weights, a sigma, the Z terms' (the explicit pass's, the walk's,
/// the operator's, the connection's and [`sa_terms::Spans::with_terms`]',
/// and where a pair is equal its [`Rotations::Every`] twin's), and on gpu0
/// a multiplier at every pair, the coupled product's columns and rows, and
/// their pinned host end; then ζ's ([`zeta_terms::Spans`]' and
/// [`xx::Spans`]' over the coordinates' columns), the CP columns at every
/// pair's rotation and ζ's folded RDMs on gpu0, and pinned the polarized
/// halves and the pieces; then on gpu0 a pair's transition Fock matrices,
/// [`fock::build`]'s scratch and its transition gradient; then
/// [`zeta_third`]'s, [`third::Spans`]', [`xyz::Spans`]', [`xxl::Spans`]',
/// [`xx_r::Spans`]' and [`k0::Spans`]' over the coordinates' columns.
pub struct Spans {
    mix: ResponseSpans,
    k2: K2Spans,
    k10: K10Spans,
    sigma: SigmaSpans,
    explicit: hessian_explicit::Spans,
    walk: derivative::Spans,
    op: third_derivative::Spans,
    connection: exy::Spans,
    terms: sa_terms::Spans,
    terms_every: Option<sa_terms::Spans>,
    multiplier: Span<f64>,
    coupled: [Span<f64>; 4],
    host: Span<f64>,
    zeta: zeta_terms::Spans,
    xx: xx::Spans,
    every: Span<f64>,
    folded: [Span<f64>; 2],
    polarized: [Span<f64>; 6],
    pieces: Span<f64>,
    pair_fock: [Span<f64>; 4],
    pair_scratch: Span<f64>,
    pair_rows: Span<f64>,
    third: third::Spans,
    moved: xyz::Spans,
    along: xxl::Spans,
    turned: xx_r::Spans,
    triple: k0::Spans,
    shape: Shape,
}

/// The extents, a column's length at every pair's rotation, the weights
/// and the roots' strings, which [`Tenants`] keeps.
struct Shape {
    orbitals: (usize, usize, usize),
    n: usize,
    every: usize,
    weights: Vec<f64>,
    sets: (StringSet, StringSet),
    bytes: (usize, usize),
    others: (usize, usize),
}

/// What every group of [`Spans::new`] reads its lengths off: the layout's
/// arguments, the packed pairs `count` and every root's CI rows `lr`.
struct Sizes<'a> {
    dims: &'a EriDims,
    n_atom: usize,
    orbitals: (usize, usize, usize),
    sets: &'a (StringSet, StringSet),
    weights: &'a [f64],
    most: usize,
    count: usize,
    lr: usize,
}

/// The Z terms' spans, the multiplier's and the coupled product's, with
/// the sigma's sizing the walks are laid by.
struct ZSpans {
    sizing: SigmaSpans,
    explicit: hessian_explicit::Spans,
    walk: derivative::Spans,
    op: third_derivative::Spans,
    connection: exy::Spans,
    terms: sa_terms::Spans,
    terms_every: Option<sa_terms::Spans>,
    multiplier: Span<f64>,
    coupled: [Span<f64>; 4],
    host: Span<f64>,
}

/// ζ's Hessian shares' spans and a pair's transition gradient's.
struct ZetaSpans {
    zeta: zeta_terms::Spans,
    xx: xx::Spans,
    every: Span<f64>,
    folded: [Span<f64>; 2],
    polarized: [Span<f64>; 6],
    pieces: Span<f64>,
    pair_fock: [Span<f64>; 4],
    pair_scratch: Span<f64>,
    pair_rows: Span<f64>,
}

/// [`zeta_third`]'s spans.
struct ThirdSpans {
    third: third::Spans,
    moved: xyz::Spans,
    along: xxl::Spans,
    turned: xx_r::Spans,
    triple: k0::Spans,
}

impl Sizes<'_> {
    /// Lays the Z terms' spans: the explicit pass's, the walk's, the
    /// operator's, the connection's and the terms', the multiplier, the
    /// coupled product's columns and rows and the pinned host end.
    fn z_terms(&self, device: &mut Layout, pinned: &mut Layout) -> Result<ZSpans> {
        let Self {
            dims,
            n_atom,
            orbitals,
            sets,
            weights,
            most,
            count,
            lr,
        } = *self;
        let (_, _, a) = orbitals;
        let r = weights.len();
        let start = (device.bytes(), pinned.bytes());
        let explicit = hessian_explicit::Spans::past(start.into(), dims, n_atom, orbitals, most)
            .with_rotation();
        let _: Span<u8> = device.span(explicit.gpu0().0 - start.0);
        let _: Span<u8> = pinned.span(explicit.gpu0().1 - start.1);
        let sizing = SigmaSpans::new(&mut Layout::new(), &sets.0, &sets.1)?;
        let walk = derivative::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            &sizing,
            orbitals,
            (r, most),
        )
        .with_rotation((&mut *device, &mut *pinned));
        let op = third_derivative::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            (&sets.0, &sets.1),
            orbitals,
            r,
        )?;
        let connection =
            exy::Spans::new((&mut *device, &mut *pinned), dims, n_atom, orbitals, most)
                .with_rotation(&mut *device);
        let dim = lr / r;
        let terms = sa_terms::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            orbitals,
            (dim, weights),
            (most, most),
        )?
        .with_terms((&mut *device, &mut *pinned), n_atom);
        let terms_every = match rotating_pairs(weights).all(|rotates| rotates) {
            true => None,
            false => Some(
                sa_terms::Spans::with_rotations(
                    (&mut *device, &mut *pinned),
                    dims,
                    orbitals,
                    (dim, weights),
                    (most, most),
                    Rotations::Every,
                )?
                .with_terms((&mut *device, &mut *pinned), n_atom),
            ),
        };
        let multiplier = device.span(count + lr + r * (r - 1) / 2);
        let coupled = [count, lr, count, lr].map(|len| device.span(len));
        let every = count + lr + r * (r - 1) / 2;
        let host = pinned.span(every.max(a.pow(4)));
        Ok(ZSpans {
            sizing,
            explicit,
            walk,
            op,
            connection,
            terms,
            terms_every,
            multiplier,
            coupled,
            host,
        })
    }

    /// Lays ζ's spans over the coordinates' columns, `sizing` the sigma's:
    /// the shares', the CP columns at every pair's rotation, the folded
    /// RDMs, the polarized halves and the pieces, and a pair's transition
    /// Fock matrices, scratch and gradient.
    fn zeta(
        &self,
        device: &mut Layout,
        pinned: &mut Layout,
        sizing: &SigmaSpans,
    ) -> Result<ZetaSpans> {
        let Self {
            dims,
            n_atom,
            orbitals,
            weights,
            most,
            count,
            lr,
            ..
        } = *self;
        let (m, _, a) = orbitals;
        let r = weights.len();
        let dim = lr / r;
        let n3 = 3 * n_atom;
        let every = count + lr + r * (r - 1) / 2;
        let zeta = zeta_terms::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            orbitals,
            (dim, r),
            (most, n_atom),
        )?;
        let xx = xx::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            sizing,
            orbitals,
            (r, n3),
        )?;
        let every_columns = device.span(n3 * every);
        let folded = [a * a, a.pow(4)].map(|len| device.span(len));
        let polarized = [a * a, a.pow(4), n3 * m * m, n3 * count, n3 * lr, n3 * r * r]
            .map(|len| pinned.span(len));
        let q = dims.n_aux;
        let pieces = pinned.span(7 * n3 * n3 + 2 * dims.n_ao * dims.n_ao + q * q);
        let pair_fock = [m * m, m * m, m * m, count].map(|len| device.span(len));
        let pair_scratch = device.span(fock::scratch_len(dims.n_ao, m, a));
        let pair_rows = device.span(count);
        Ok(ZetaSpans {
            zeta,
            xx,
            every: every_columns,
            folded,
            polarized,
            pieces,
            pair_fock,
            pair_scratch,
            pair_rows,
        })
    }

    /// Lays [`zeta_third`]'s spans over the coordinates' columns.
    fn third(&self, device: &mut Layout, pinned: &mut Layout) -> Result<ThirdSpans> {
        let Self {
            dims,
            n_atom,
            orbitals,
            sets,
            weights,
            most,
            lr,
            ..
        } = *self;
        let r = weights.len();
        let dim = lr / r;
        let n3 = 3 * n_atom;
        let third = third::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            orbitals,
            (dim, r),
            n3,
            n_atom,
        )?;
        let moved = xyz::Spans::new((&mut *device, &mut *pinned), dims, n_atom, orbitals);
        let along = xxl::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            orbitals,
            (dim, weights),
            (most, n_atom),
        )?;
        let turned = xx_r::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            orbitals,
            (dim, weights),
            n3,
            (most, n_atom),
        )?;
        let triple = k0::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            (&sets.0, &sets.1),
            orbitals,
            r,
            n3,
        )?;
        Ok(ThirdSpans {
            third,
            moved,
            along,
            turned,
            triple,
        })
    }
}

impl Spans {
    /// The layout for `n_atom` atoms at `(n_mo, n_core, n_act)` orbitals of
    /// the manager of `dims`, the state average at `weights` over the
    /// roots' strings `sets`, the walks in runs of at most `most` atoms,
    /// laid past what `device` and `pinned` hold. The manager is made at a
    /// least holding `df_cubic::response_least`, `sa_terms::least`,
    /// `hessian_explicit::least`, `exy::least` and [`xx::least`], and for
    /// [`zeta_third`] `hessian_explicit::rotated_least` and
    /// [`EriManager::transform_least`] and
    /// [`EriManager::transform_derivative_least`] at `(n_mo, n_mo)`.
    ///
    /// [`EriManager::transform_least`]: fb_integrals::df_eri::EriManager::transform_least
    /// [`EriManager::transform_derivative_least`]: fb_integrals::df_eri::EriManager::transform_derivative_least
    ///
    /// # Errors
    /// [`ResponseSpans::mixture`]'s, [`cas_parts::spans`]',
    /// [`SigmaSpans::new`]'s, [`third_derivative::Spans::new`]'s,
    /// [`sa_terms::Spans::new`]'s, [`zeta_terms::Spans::new`]'s,
    /// [`xx::Spans::new`]'s, [`third::Spans::new`]'s, [`xxl::Spans::new`]'s,
    /// [`xx_r::Spans::new`]'s and [`k0::Spans::new`]'s.
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: &(StringSet, StringSet),
        weights: &[f64],
        most: usize,
    ) -> Result<Self> {
        let (m, nc, a) = orbitals;
        let r = weights.len();
        let count = Pairs::new(m, nc, a)?.count();
        let lr = r * sets.0.count() * sets.1.count();
        let mix = ResponseSpans::mixture(
            (&mut *device, &mut *pinned),
            (dims, n_atom),
            orbitals,
            sets,
            r,
            most,
        )?;
        let (k2, k10) = cas_parts::spans(
            (&mut *device, &mut *pinned),
            (dims, n_atom),
            orbitals,
            sets,
            weights,
            most,
        )?;
        let sigma = SigmaSpans::new(device, &sets.0, &sets.1)?;
        let sizes = Sizes {
            dims,
            n_atom,
            orbitals,
            sets,
            weights,
            most,
            count,
            lr,
        };
        let z = sizes.z_terms(device, pinned)?;
        let zeta = sizes.zeta(device, pinned, &z.sizing)?;
        let third = sizes.third(device, pinned)?;
        let others = [mix.others(), k2.others(), z.explicit.others()]
            .into_iter()
            .fold((0, 0), |l, o| (l.0.max(o.0), l.1.max(o.1)));
        Ok(Self {
            mix,
            k2,
            k10,
            sigma,
            explicit: z.explicit,
            walk: z.walk,
            op: z.op,
            connection: z.connection,
            terms: z.terms,
            terms_every: z.terms_every,
            multiplier: z.multiplier,
            coupled: z.coupled,
            host: z.host,
            zeta: zeta.zeta,
            xx: zeta.xx,
            every: zeta.every,
            folded: zeta.folded,
            polarized: zeta.polarized,
            pieces: zeta.pieces,
            pair_fock: zeta.pair_fock,
            pair_scratch: zeta.pair_scratch,
            pair_rows: zeta.pair_rows,
            third: third.third,
            moved: third.moved,
            along: third.along,
            turned: third.turned,
            triple: third.triple,
            shape: Shape {
                orbitals,
                n: 3 * n_atom,
                every: count + lr + r * (r - 1) / 2,
                weights: weights.to_vec(),
                sets: sets.clone(),
                bytes: (device.bytes(), pinned.bytes()),
                others,
            },
        })
    }

    /// The `(device, pinned)` bytes on gpu0, the layouts' tenants before
    /// these included.
    #[must_use]
    pub fn bytes(&self) -> (usize, usize) {
        self.shape.bytes
    }

    /// The `(device, pinned)` bytes on every other GPU: the walks' and the
    /// explicit passes' resident scratch there.
    #[must_use]
    pub fn others(&self) -> (usize, usize) {
        self.shape.others
    }

    /// The tenants carved from `lease`, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `lease`: the layout is
    /// carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, lease: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| lease.device(GPU0, span);
        Tenants {
            mix: self.mix.carve(lease),
            k2: self.k2.carve(lease),
            k10: self.k10.carve(lease),
            sigma: self.sigma.carve(lease, GPU0),
            explicit: self.explicit.carve(lease),
            walk: self.walk.carve(lease),
            op: self.op.carve(lease),
            connection: self.connection.carve(lease),
            terms: self.terms.carve(lease),
            terms_every: self.terms_every.map(|spans| spans.carve(lease)),
            multiplier: dev(self.multiplier),
            coupled: self.coupled.map(dev),
            host: Some(lease.pinned(GPU0, self.host)),
            zeta: self.zeta.carve(lease),
            xx: self.xx.carve(lease),
            every: dev(self.every),
            folded: self.folded.map(dev),
            polarized: self.polarized.map(|span| lease.pinned(GPU0, span)),
            pieces: lease.pinned(GPU0, self.pieces),
            pair_fock: self.pair_fock.map(dev),
            pair_scratch: dev(self.pair_scratch),
            pair_rows: dev(self.pair_rows),
            third: self.third.carve(lease),
            moved: self.moved.carve(lease),
            along: self.along.carve(lease),
            turned: self.turned.carve(lease),
            triple: self.triple.carve(lease),
            shape: self.shape,
        }
    }
}

/// [`Spans`] carved.
pub struct Tenants<'a> {
    mix: ResponseTenants<'a>,
    k2: K2Tenants<'a>,
    k10: K10Tenants<'a>,
    sigma: Sigma<'a>,
    explicit: hessian_explicit::Tenants<'a>,
    walk: derivative::Tenants<'a>,
    op: third_derivative::Tenants<'a>,
    connection: exy::Tenants<'a>,
    terms: sa_terms::Tenants<'a>,
    terms_every: Option<sa_terms::Tenants<'a>>,
    multiplier: DeviceScratch<'a, f64>,
    coupled: [DeviceScratch<'a, f64>; 4],
    host: Option<PinnedScratch<'a, f64>>,
    zeta: zeta_terms::Tenants<'a>,
    xx: xx::Tenants<'a>,
    every: DeviceScratch<'a, f64>,
    folded: [DeviceScratch<'a, f64>; 2],
    polarized: [PinnedScratch<'a, f64>; 6],
    pieces: PinnedScratch<'a, f64>,
    pair_fock: [DeviceScratch<'a, f64>; 4],
    pair_scratch: DeviceScratch<'a, f64>,
    pair_rows: DeviceScratch<'a, f64>,
    third: third::Tenants<'a>,
    moved: xyz::Tenants<'a>,
    along: xxl::Tenants<'a>,
    turned: xx_r::Tenants<'a>,
    triple: k0::Tenants<'a>,
    shape: Shape,
}

impl Tenants<'_> {
    /// `(n_mo, n_core, n_act)`, the layout's.
    pub(in crate::nevpt2::cubic) fn orbitals(&self) -> (usize, usize, usize) {
        self.shape.orbitals
    }
}
