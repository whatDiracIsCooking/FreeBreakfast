//! Computes the one-root body's CASSCF side, in one layout
//! (`docs/nevpt2_cubic.md`, "One root, assembled", "The κ_oo rows at third
//! order").
//!
//! Its parts are `cas` and `z_terms` by [`cas_parts::groups`], `koo_rows`
//! by [`cas_parts::rows`] (eq. wsh's W^A, the operator's orbital rows at
//! λ^A), and `multiplier_z` by [`multiplier_z`] over
//! [`sa_terms::Tenants::z_terms`] at λ̃^C = λ^C +
//! [`cas_parts::frame_multipliers`] at κ_oo^C + ½ κ_nr^C. Each `(3
//! n_atom)³` over the caller's coordinates, unsummed.
//!
//! **One coordinate set.** Every stack it takes, the CP columns, (Z, z)^C,
//! κ and b^A's shares, is a column a coordinate in the caller's order; the
//! integral derivatives inside the parts are over the unit Cartesians.
//! At a Cs point under SC the caller projects the stacks into the plane,
//! and the parts' Cartesian indices with them.

use contracts::debug_requires;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::eq;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::df_cubic::{K2Inputs, K2Spans, K2Tenants, K10Spans, K10Tenants};
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::third_derivative::{self, ThirdDerivative};
use fb_mcscf::{derivative, exy, hessian_explicit, home, sa_terms};

use super::super::{cas_parts, multiplier_z};

/// The GPU the parts run on, the build's.
const GPU0: usize = 0;
/// The one root's weight.
const ONE: [f64; 1] = [1.0];

/// Holds [`casscf`]'s tenants of the caller's step scratch, all past what
/// the caller's layouts hold.
///
/// They are [`cas_parts::spans`]' K2 and K10 spans, a sigma, the Z terms'
/// (the explicit pass's, the walk's, the operator's, the connection's and
/// [`sa_terms::Spans::with_terms`]'), and on gpu0 a multiplier, the
/// coupled product's column and rows, and their pinned host end.
pub struct Spans {
    k2: K2Spans,
    k10: K10Spans,
    sigma: SigmaSpans,
    explicit: hessian_explicit::Spans,
    walk: derivative::Spans,
    op: third_derivative::Spans,
    connection: exy::Spans,
    terms: sa_terms::Spans,
    multiplier: Span<f64>,
    coupled: [Span<f64>; 4],
    host: Span<f64>,
    shape: Shape,
}

/// The extents and the root's strings, which [`Tenants`] keeps.
struct Shape {
    orbitals: (usize, usize, usize),
    n: usize,
    sets: (StringSet, StringSet),
    bytes: (usize, usize),
    others: (usize, usize),
}

impl Spans {
    /// The layout for `n_atom` atoms at `(n_mo, n_core, n_act)` orbitals of
    /// the manager of `dims` and the root's strings `sets`, the walks in
    /// runs of at most `most` atoms, laid past what `device` and `pinned`
    /// hold. The manager is made at a least holding
    /// `df_cubic::response_least`, `sa_terms::least`,
    /// `hessian_explicit::least` and `exy::least`.
    ///
    /// # Errors
    /// [`cas_parts::spans`]', [`SigmaSpans::new`]'s,
    /// [`third_derivative::Spans::new`]'s and [`sa_terms::Spans::new`]'s.
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: &(StringSet, StringSet),
        most: usize,
    ) -> Result<Self> {
        let (m, nc, a) = orbitals;
        let count = Pairs::new(m, nc, a)?.count();
        let dim = sets.0.count() * sets.1.count();
        let size = count + dim;
        let (k2, k10) = cas_parts::spans(
            (&mut *device, &mut *pinned),
            (dims, n_atom),
            orbitals,
            sets,
            &ONE,
            most,
        )?;
        let sigma = SigmaSpans::new(device, &sets.0, &sets.1)?;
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
            (1, most),
        )
        .with_rotation((&mut *device, &mut *pinned));
        let op = third_derivative::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            (&sets.0, &sets.1),
            orbitals,
            1,
        )?;
        let connection =
            exy::Spans::new((&mut *device, &mut *pinned), dims, n_atom, orbitals, most)
                .with_rotation(&mut *device);
        let terms = sa_terms::Spans::new(
            (&mut *device, &mut *pinned),
            dims,
            orbitals,
            (dim, &ONE),
            (most, most),
        )?
        .with_terms((&mut *device, &mut *pinned), n_atom);
        let multiplier = device.span(size);
        let coupled = [count, dim, count, dim].map(|len| device.span(len));
        let host = pinned.span(size);
        let others = (
            k2.others().0.max(explicit.others().0),
            k2.others().1.max(explicit.others().1),
        );
        Ok(Self {
            k2,
            k10,
            sigma,
            explicit,
            walk,
            op,
            connection,
            terms,
            multiplier,
            coupled,
            host,
            shape: Shape {
                orbitals,
                n: 3 * n_atom,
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

    /// The `(device, pinned)` bytes on every other GPU: the explicit
    /// passes' resident scratch there.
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
            k2: self.k2.carve(lease),
            k10: self.k10.carve(lease),
            sigma: self.sigma.carve(lease, GPU0),
            explicit: self.explicit.carve(lease),
            walk: self.walk.carve(lease),
            op: self.op.carve(lease),
            connection: self.connection.carve(lease),
            terms: self.terms.carve(lease),
            multiplier: dev(self.multiplier),
            coupled: self.coupled.map(dev),
            host: Some(lease.pinned(GPU0, self.host)),
            shape: self.shape,
        }
    }
}

/// [`Spans`] carved.
pub struct Tenants<'a> {
    k2: K2Tenants<'a>,
    k10: K10Tenants<'a>,
    sigma: Sigma<'a>,
    explicit: hessian_explicit::Tenants<'a>,
    walk: derivative::Tenants<'a>,
    op: third_derivative::Tenants<'a>,
    connection: exy::Tenants<'a>,
    terms: sa_terms::Tenants<'a>,
    multiplier: DeviceScratch<'a, f64>,
    coupled: [DeviceScratch<'a, f64>; 4],
    host: Option<PinnedScratch<'a, f64>>,
    shape: Shape,
}

/// `cas`, `z_terms`, `koo_rows` and `multiplier_z` (the module's) added
/// onto `into`'s four, each `(3 n_atom)³` at `(A n + B) n + C`.
///
/// On gpu0 under the manager's lock and every GPU's: `input` the point at
/// one root of weight 1 and the CP columns, packed, which `columns` holds
/// apart; `relaxed` the CASSCF operator there and `sets` the root's
/// strings; `z` the Lagrangian's (Z, z), packed. On the host a column a
/// coordinate: `lambdas` the first-order multipliers (Z, z)^C, packed;
/// `kappa` (κ_nr, κ_oo), `n_mo²` column-major; `shares` b^A's E_cas and Z
/// shares summed, the packed pairs; and `x_n` the source term X_N,
/// `n_mo²`.
///
/// # Errors
/// [`cas_parts::groups`]', the operator's product's and construction's,
/// [`sa_terms::Tenants::z_terms`]', an upload's and a read's, each part
/// holding what came before.
///
/// # Panics
/// If an earlier read through the tenants failed, which took their host
/// end with it. [`cas_parts::groups`]' and
/// [`sa_terms::Tenants::z_terms`]'.
#[debug_requires(eq!(input.point.weights, &ONE[..]), "the point is one root of weight 1")]
#[debug_requires(
    eq!(lambdas.len(), tenants.shape.n * z.len())
        && eq!(input.lambda.len(), lambdas.len())
        && eq!(columns.size(), z.len()),
    "(Z, z)^C and the CP columns a column a coordinate, in z's layout"
)]
#[debug_requires(
    eq!(kappa.0.len(), tenants.shape.n * x_n.len())
        && eq!(kappa.1.len(), kappa.0.len())
        && eq!(shares.len(), tenants.shape.n * columns.count),
    "κ and the shares a column a coordinate"
)]
#[debug_requires(
    into.iter().all(|t| t.len() == tenants.shape.n.pow(3)),
    "each part is (3 n_atom)³"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn casscf(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (tenants, relaxed, sets): (
        &mut Tenants<'_>,
        &mut RelaxedHessian<'_, '_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    (input, columns): (&K2Inputs<'_>, &Columns<'_>),
    z: &[f64],
    (lambdas, kappa, shares, x_n): (&[f64], (&[f64], &[f64]), &[f64], &[f64]),
    into: [&mut [f64]; 4],
) -> Status {
    let (m, nc, a) = tenants.shape.orbitals;
    let pairs = Pairs::new(m, nc, a)?;
    let (size, count) = (z.len(), pairs.count());
    let line = Line {
        manager,
        dims,
        sets,
        input,
        columns,
        z,
        lambdas,
        kappa_nr: kappa.0,
        kappa_oo: kappa.1,
        pairs,
        orbitals: (m, nc, a),
        n: tenants.shape.n,
        size,
        count,
        dim: size - count,
    };
    let [cas, z_terms, koo, mz] = into;
    line.z_groups(held, tenants, [cas, z_terms])?;
    let root = line.host_root(held, tenants)?;
    let gamma = line.operator_rows(held, tenants, relaxed)?;
    let rows = cas_parts::rows(&line.pairs, m, x_n, kappa, (shares, &gamma));
    koo.iter_mut().zip(rows).for_each(|(k, r)| *k += r);
    line.multiplier_term(held, tenants, &root, mz)
}

/// What every stage of [`casscf`] reads: the manager's, the point and the
/// operator's strings, the stacks the stages share and the extents.
struct Line<'a> {
    manager: &'a EriManager,
    dims: &'a EriDims,
    sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    input: &'a K2Inputs<'a>,
    columns: &'a Columns<'a>,
    z: &'a [f64],
    lambdas: &'a [f64],
    kappa_nr: &'a [f64],
    kappa_oo: &'a [f64],
    pairs: Pairs,
    /// `(n_mo, n_core, n_act)`.
    orbitals: (usize, usize, usize),
    /// The coordinates.
    n: usize,
    /// z's length, a column of `lambdas`.
    size: usize,
    /// The packed pairs.
    count: usize,
    /// The root's determinants.
    dim: usize,
}

impl Line<'_> {
    /// Adds `cas` and `z_terms` onto `into` by [`cas_parts::groups`].
    #[track_caller]
    fn z_groups(
        &self,
        held: &mut Held<'_>,
        tenants: &mut Tenants<'_>,
        into: [&mut [f64]; 2],
    ) -> Status {
        let Tenants { k2, k10, sigma, .. } = tenants;
        #[expect(
            clippy::disallowed_macros,
            reason = "the null z^x groups takes, λ^x's shape"
        )]
        let zero = vec![0.0; self.input.lambda.len()];
        cas_parts::groups(
            self.manager,
            self.dims,
            held,
            (&mut *k2, &mut *k10, &mut *sigma, self.sets),
            self.input,
            (self.z, &zero),
            into,
        )
    }

    /// Reads the root onto the host, for the frame multipliers.
    #[track_caller]
    fn host_root(&self, held: &mut Held<'_>, tenants: &mut Tenants<'_>) -> Result<Vec<f64>> {
        let (host, dim) = (&mut tenants.host, self.dim);
        let roots = part(&self.input.point.roots, 0, dim);
        let end = home(host, "the root's");
        let end = turn_read!(held.gpu(GPU0).stream().download(end, &roots)?)?;
        let root = end[..dim].to_vec();
        *host = Some(end);
        Ok(root)
    }

    /// Computes W^A's operator rows at λ^A, the coupled product's orbital
    /// rows, a packed-pairs column a coordinate.
    #[track_caller]
    fn operator_rows(
        &self,
        held: &mut Held<'_>,
        tenants: &mut Tenants<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
    ) -> Result<Vec<f64>> {
        let Tenants { coupled, host, .. } = tenants;
        let (n, size, count, dim) = (self.n, self.size, self.count, self.dim);
        #[expect(
            clippy::disallowed_macros,
            reason = "a packed-pairs column a coordinate"
        )]
        let mut gamma = vec![0.0; n * count];
        for (lambda, rows) in self.lambdas.chunks(size).zip(gamma.chunks_mut(count)) {
            let [x_o, x_c, y_o, y_c] = &mut *coupled;
            let mut end = home(host, "the operator's");
            end[..size].copy_from_slice(lambda);
            let stream = held.gpu(GPU0).stream();
            let end = turn_read!(stream.upload(&mut part_mut(x_o, 0, count), end)?)?;
            let mut end = end;
            end[..dim].copy_from_slice(&lambda[count..]);
            let end = turn_read!(stream.upload(&mut part_mut(x_c, 0, dim), end)?)?;
            *host = Some(end);
            relaxed.apply_coupled(
                held,
                1,
                (&part(x_o, 0, count), &part(x_c, 0, dim), &[]),
                (
                    &mut part_mut(y_o, 0, count),
                    &mut part_mut(y_c, 0, dim),
                    &mut [],
                ),
            )?;
            let end = home(host, "the operator's");
            let end = turn_read!(
                held.gpu(GPU0)
                    .stream()
                    .download(end, &part(y_o, 0, count))?
            )?;
            rows.copy_from_slice(&end[..count]);
            *host = Some(end);
        }
        Ok(gamma)
    }

    /// Adds the multiplier term at λ̃^C onto `mz`, a coordinate's frame turn
    /// at a time, `root` the root on the host.
    #[track_caller]
    fn multiplier_term(
        &self,
        held: &mut Held<'_>,
        tenants: &mut Tenants<'_>,
        root: &[f64],
        mz: &mut [f64],
    ) -> Status {
        let n = self.n;
        #[expect(clippy::disallowed_macros, reason = "one coordinate's n² block")]
        let mut block = vec![0.0; n * n];
        multiplier_z(
            0..n,
            &mut block,
            |c, block| {
                let tilde = self.lambda_tilde(c, &tenants.shape, root);
                self.z_block(held, tenants, &tilde, block)
            },
            mz,
        )
    }

    /// Computes λ̃^C at coordinate `c` on the host: λ^C and the frame
    /// multipliers at κ_oo^C + ½ κ_nr^C.
    fn lambda_tilde(&self, c: usize, shape: &Shape, root: &[f64]) -> Vec<f64> {
        let (m, _, _) = self.orbitals;
        let (m2, size) = (m * m, self.size);
        let half: Vec<f64> = (self.kappa_oo[c * m2..][..m2].iter())
            .zip(&self.kappa_nr[c * m2..][..m2])
            .map(|(o, r)| o + 0.5 * r)
            .collect();
        let mut tilde = cas_parts::frame_multipliers(
            &self.pairs,
            self.orbitals,
            &half,
            &self.z[..self.count],
            (root, &ONE, (&shape.sets.0, &shape.sets.1)),
        );
        tilde
            .iter_mut()
            .zip(&self.lambdas[c * size..][..size])
            .for_each(|(t, l)| *t += l);
        tilde
    }

    /// Writes the Z terms at one λ̃^C, `tilde`, into `block`: the upload of
    /// λ̃^C, the operator there and [`sa_terms::Tenants::z_terms`].
    #[track_caller]
    fn z_block(
        &self,
        held: &mut Held<'_>,
        tenants: &mut Tenants<'_>,
        tilde: &[f64],
        block: &mut [f64],
    ) -> Status {
        let Tenants {
            sigma,
            explicit,
            walk,
            op: op_tenants,
            connection,
            terms,
            multiplier,
            host,
            ..
        } = tenants;
        let (input, size, dim) = (self.input, self.size, self.dim);
        let point = input.point;
        let (s_x, h_x) = input.first;
        let mut end = home(host, "the multiplier's");
        end[..size].copy_from_slice(tilde);
        let end = turn_read!(
            held.gpu(GPU0)
                .stream()
                .upload(&mut part_mut(&mut *multiplier, 0, size), end)?
        )?;
        *host = Some(end);
        let mut op = ThirdDerivative::new(
            self.manager,
            (self.dims, input.basis.0),
            held,
            (point.c, point.h),
            self.sets,
            (part(&point.roots, 0, dim), &ONE),
            part(&*multiplier, 0, size),
            &mut *op_tenants,
        )?;
        terms.z_terms(
            self.manager,
            (self.dims, input.basis),
            held,
            (&mut *walk, &mut *sigma, self.sets),
            (&mut *connection, &mut *explicit),
            &mut op,
            (s_x, h_x, input.charges),
            input.fit,
            point,
            input.active,
            (self.columns, tilde),
            block,
        )
    }
}
