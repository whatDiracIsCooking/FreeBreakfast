//! A QD state's body's CASSCF side at a fixed symmetric W whose pairs all
//! rotate (`docs/nevpt2_cubic.md`, "A QD state", "The κ_oo rows at third
//! order", "One root, assembled"), in one layout, the QD sibling of
//! [`one_root::casscf`](super::super::one_root::casscf): E_ρ's k = 2, 1
//! and 0 at ρ = diag W by [`mixture`], every pair's rotation a parameter;
//! `z_terms` by [`cas_parts::groups`] at the point's weights; `koo_rows`
//! by [`cas_parts::rows`] (eq. wsh's W^A over the state average's
//! operator rows at λ^A); and `multiplier_z` by [`multiplier_z`] over
//! [`sa_terms::Tenants::z_terms`] at λ̃^C = λ^C +
//! [`cas_parts::frame_multipliers`] at κ_oo^C + ½ κ_nr^C, every root's CI
//! rows and Θ at the rotating pairs. Each `(3 n_atom)³` over the caller's
//! coordinates, unsummed. E_ρ's k = 3 is the skeleton step's, at the
//! Lagrangian's relaxed density, not this side's.
//!
//! **One coordinate set**, as `one_root::casscf`'s: every stack it takes
//! is a column a coordinate in the caller's order, and the integral
//! derivatives inside the parts are over the unit Cartesians.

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

use super::super::cas_parts;
use super::super::multiplier_z;
use crate::df_cubic::{
    K2Inputs, K2Spans, K2Tenants, K10Spans, K10Tenants, ResponseSpans, ResponseTenants, mixture,
};
use crate::hessian_response::Columns;
use crate::home;
use crate::orbital_pairs::Pairs;
use crate::relaxed_hessian::RelaxedHessian;
use crate::third_derivative::{self, ThirdDerivative};
use crate::zvector::rotating_pairs;
use crate::{derivative, exy, hessian_explicit, sa_terms};

/// The GPU the parts run on, the build's.
const GPU0: usize = 0;

/// [`casscf`]'s tenants of the caller's step scratch, all past what the
/// caller's layouts hold: [`ResponseSpans::mixture`]'s, then
/// [`cas_parts::spans`]' at the weights, a sigma, the Z terms' (the
/// explicit pass's, the walk's, the operator's, the connection's and
/// [`sa_terms::Spans::with_terms`]'), and on gpu0 a multiplier, the
/// coupled product's columns and rows, and their pinned host end.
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
    multiplier: Span<f64>,
    coupled: [Span<f64>; 4],
    host: Span<f64>,
    shape: Shape,
}

/// The extents, the weights and the roots' strings, which [`Tenants`]
/// keeps.
struct Shape {
    orbitals: (usize, usize, usize),
    n: usize,
    weights: Vec<f64>,
    sets: (StringSet, StringSet),
    bytes: (usize, usize),
    others: (usize, usize),
}

impl Spans {
    /// The layout for `n_atom` atoms at `(n_mo, n_core, n_act)` orbitals of
    /// the manager of `dims`, the state average at `weights` over the
    /// roots' strings `sets`, the walks in runs of at most `most` atoms,
    /// laid past what `device` and `pinned` hold. The manager is made at a
    /// least holding `df_cubic::response_least`, `sa_terms::least`,
    /// `hessian_explicit::least` and `exy::least`.
    ///
    /// # Errors
    /// [`ResponseSpans::mixture`]'s, [`cas_parts::spans`]',
    /// [`SigmaSpans::new`]'s, [`third_derivative::Spans::new`]'s and
    /// [`sa_terms::Spans::new`]'s.
    #[debug_requires(
        rotating_pairs(weights).all(|p| p),
        "every pair rotates: an equal pair's ζ is not this side's yet"
    )]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (dims, n_atom): (&EriDims, usize),
        orbitals: (usize, usize, usize),
        sets: &(StringSet, StringSet),
        weights: &[f64],
        most: usize,
    ) -> Result<Spans> {
        let (m, nc, a) = orbitals;
        let r = weights.len();
        let count = Pairs::new(m, nc, a)?.count();
        let lr = r * sets.0.count() * sets.1.count();
        let size = count + lr + rotating_pairs(weights).filter(|&p| p).count();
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
        let start = (device.bytes(), pinned.bytes());
        let explicit =
            hessian_explicit::Spans::past(start, dims, n_atom, orbitals, most).with_rotation();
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
        let multiplier = device.span(size);
        let coupled = [count, lr, count, lr].map(|len| device.span(len));
        let host = pinned.span(size);
        let others = [mix.others(), k2.others(), explicit.others()]
            .into_iter()
            .fold((0, 0), |l, o| (l.0.max(o.0), l.1.max(o.1)));
        Ok(Spans {
            mix,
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
            multiplier: dev(self.multiplier),
            coupled: self.coupled.map(dev),
            host: Some(lease.pinned(GPU0, self.host)),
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
    multiplier: DeviceScratch<'a, f64>,
    coupled: [DeviceScratch<'a, f64>; 4],
    host: Option<PinnedScratch<'a, f64>>,
    shape: Shape,
}

/// E_ρ's k = 2, 1 and 0, `z_terms`, `koo_rows` and `multiplier_z` (the
/// module's) added onto `into`'s six, each `(3 n_atom)³` at `(A n + B) n
/// + C`, at one W.
///
/// On gpu0 under the manager's lock and every GPU's: `average` the state
/// average's point and the CP columns, packed, which `columns` holds
/// apart; `roots` each root's inputs at its one-hot weights, the same
/// columns ([`mixture`]'s, every pair rotating); `relaxed` the CASSCF
/// operator at the average and `sets` the roots' strings. On the host:
/// `w` the symmetric W, `n_roots²`, of which ρ = diag W; `z` the
/// Lagrangian's (Z, {z_r}, Θ), packed; and a column a coordinate,
/// `lambdas` the first-order multipliers (Z, {z_r}, Θ)^C, packed;
/// `kappa` (κ_nr, κ_oo), `n_mo²` column-major; `shares` b^A's E_ρ, Z
/// and pairs shares summed, the packed pairs; and `x_n` the source term
/// X_N, `n_mo²`.
///
/// # Errors
/// [`mixture`]'s, [`cas_parts::groups`]', the operator's product's and
/// construction's, [`sa_terms::Tenants::z_terms`]', an upload's and a
/// read's, each part holding what came before.
///
/// # Panics
/// If an earlier read through the tenants failed, which took their host
/// end with it. [`mixture`]'s, [`cas_parts::groups`]' and
/// [`sa_terms::Tenants::z_terms`]'.
#[debug_requires(
    eq!(average.point.weights, &tenants.shape.weights[..])
        && eq!(roots.len(), tenants.shape.weights.len())
        && eq!(w.len(), roots.len().pow(2)),
    "the average is the layout's, a root's inputs a weight, W n_roots²"
)]
#[debug_requires(
    eq!(lambdas.len(), tenants.shape.n * z.len())
        && eq!(average.lambda.len(), lambdas.len())
        && eq!(columns.size(), z.len()),
    "(Z, {z_r}, Θ)^C and the CP columns a column a coordinate, in z's layout"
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
#[allow(
    clippy::too_many_arguments,
    reason = "mixture's, groups' and the Z terms': the manager's, the tenants and the operator, the points, W and the multipliers, the stacks and the parts"
)]
#[allow(clippy::type_complexity, reason = "the host stacks, spelled out once")]
#[allow(
    clippy::too_many_lines,
    reason = "E_ρ, the Z terms, the operator rows and the multiplier term, in order"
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
    (average, roots, columns): (&K2Inputs<'_>, &[K2Inputs<'_>], &Columns<'_>),
    (w, z): (&[f64], &[f64]),
    (lambdas, kappa, shares, x_n): (&[f64], (&[f64], &[f64]), &[f64], &[f64]),
    into: [&mut [f64]; 6],
) -> Status {
    let Tenants {
        mix,
        k2,
        k10,
        sigma,
        explicit,
        walk,
        op: op_tenants,
        connection,
        terms,
        multiplier,
        coupled,
        host,
        shape,
    } = tenants;
    let (m, nc, a) = shape.orbitals;
    let pairs = Pairs::new(m, nc, a)?;
    let weights = &shape.weights[..];
    let r = weights.len();
    let (n, m2, size) = (shape.n, m * m, z.len());
    let count = pairs.count();
    let lr = columns.rows;
    let n_theta = size - count - lr;
    let [e2, e1, e0, z_terms, koo, mz] = into;

    // E_ρ's places at ρ = diag W.
    #[allow(clippy::disallowed_macros, reason = "ρ, a weight a root")]
    let rho: Vec<f64> = (0..r).map(|s| w[s + r * s]).collect();
    mixture(
        manager,
        dims,
        held,
        (&mut *mix, &mut *sigma, sets),
        (roots, &rho),
        0..n,
        [&mut *e2, &mut *e1, &mut *e0],
    )?;

    // The Z terms; at a state average groups takes no `cas`, so e2 is
    // its first slot only in name.
    #[allow(
        clippy::disallowed_macros,
        reason = "the null z^x groups takes, λ^x's shape"
    )]
    let zero = vec![0.0; average.lambda.len()];
    cas_parts::groups(
        manager,
        dims,
        held,
        (&mut *k2, &mut *k10, &mut *sigma, sets),
        average,
        (z, &zero),
        [&mut *e2, &mut *z_terms],
    )?;

    // The roots on the host, for the frame multipliers.
    let on_gpu = part(&average.point.roots, 0, lr);
    let end = home(host, "the roots'");
    let end = turn_read!(held.gpu(GPU0).stream().download(end, &on_gpu)?)?;
    let every = end[..lr].to_vec();
    *host = Some(end);

    // W^A's operator rows at λ^A, the coupled product's orbital rows.
    #[allow(
        clippy::disallowed_macros,
        reason = "a packed-pairs column a coordinate, and Θ's rows"
    )]
    let (mut gamma, mut y_theta) = (vec![0.0; n * count], vec![0.0; n_theta]);
    for (lambda, rows) in lambdas.chunks(size).zip(gamma.chunks_mut(count)) {
        let [x_o, x_c, y_o, y_c] = &mut *coupled;
        let mut end = home(host, "the operator's");
        end[..count].copy_from_slice(&lambda[..count]);
        let stream = held.gpu(GPU0).stream();
        let mut end = turn_read!(stream.upload(&mut part_mut(x_o, 0, count), end)?)?;
        end[..lr].copy_from_slice(&lambda[count..count + lr]);
        let end = turn_read!(stream.upload(&mut part_mut(x_c, 0, lr), end)?)?;
        *host = Some(end);
        relaxed.apply_coupled(
            held,
            1,
            (
                &part(x_o, 0, count),
                &part(x_c, 0, lr),
                &lambda[count + lr..],
            ),
            (
                &mut part_mut(y_o, 0, count),
                &mut part_mut(y_c, 0, lr),
                &mut y_theta,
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
    let rows = cas_parts::rows(&pairs, m, x_n, kappa, (shares, &gamma));
    koo.iter_mut().zip(rows).for_each(|(k, r)| *k += r);

    // The multiplier term at λ̃^C, a coordinate's frame turn at a time.
    let point = average.point;
    let bases = (dims, average.basis);
    let (s_x, h_x) = average.first;
    #[allow(clippy::disallowed_macros, reason = "one coordinate's n² block")]
    let mut block = vec![0.0; n * n];
    multiplier_z(
        0..n,
        &mut block,
        |c, block| {
            let half: Vec<f64> = (kappa.1[c * m2..][..m2].iter())
                .zip(&kappa.0[c * m2..][..m2])
                .map(|(o, r)| o + 0.5 * r)
                .collect();
            let mut tilde = cas_parts::frame_multipliers(
                &pairs,
                (m, nc, a),
                &half,
                &z[..count],
                (&every, weights, (&shape.sets.0, &shape.sets.1)),
            );
            tilde
                .iter_mut()
                .zip(&lambdas[c * size..][..size])
                .for_each(|(t, l)| *t += l);
            let mut end = home(host, "the multiplier's");
            end[..size].copy_from_slice(&tilde);
            let end = turn_read!(
                held.gpu(GPU0)
                    .stream()
                    .upload(&mut part_mut(&mut *multiplier, 0, size), end)?
            )?;
            *host = Some(end);
            let mut op = ThirdDerivative::new(
                manager,
                (dims, average.basis.0),
                held,
                (point.c, point.h),
                sets,
                (part(&point.roots, 0, lr), weights),
                part(&*multiplier, 0, size),
                &mut *op_tenants,
            )?;
            terms.z_terms(
                manager,
                bases,
                held,
                (&mut *walk, &mut *sigma, sets),
                (&mut *connection, &mut *explicit),
                &mut op,
                (s_x, h_x, average.charges),
                average.fit,
                point,
                average.active,
                (columns, &tilde),
                block,
            )
        },
        mz,
    )
}
