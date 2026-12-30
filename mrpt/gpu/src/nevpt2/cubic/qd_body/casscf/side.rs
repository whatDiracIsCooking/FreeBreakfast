//! Adds the CASSCF side's seven parts at one W, [`casscf`]'s
//! (`docs/nevpt2_cubic.md`, "A QD state", "The κ_oo rows at third order").
//!
//! Its parts are
//! E_ρ's k = 2, 1 and 0 at ρ = diag W by [`mixture`], every pair's
//! rotation a parameter; `z_terms` by [`cas_parts::groups`] at the point's
//! weights; `koo_rows` by [`cas_parts::rows`] (eq. wsh's W^A over the
//! state average's operator rows at λ^A and ζ^A's ∇_K T, each pair's
//! transition gradient by [`fock::build`] and [`nac::transition_gradient`]
//! at its folded RDMs); `multiplier_z` by [`multiplier_z`] over
//! [`sa_terms::Tenants::z_terms`] at λ̃^C = λ^C +
//! [`cas_parts::frame_multipliers`] at κ_oo^C + ½ κ_nr^C +
//! [`cas_parts::chart_multipliers`], every root's CI rows and Θ at the
//! rotating pairs, along the CP columns with every pair's θ^A where a pair
//! is equal ([`Rotations::Every`], Θ zero there); and `zeta_hessian`, ζ's
//! Hessian shares in the multiplier term, D_AB (ζ^C·T) by [`multiplier_z`]
//! over [`zeta_terms`]' three shares, at ζ^C + [`cas_parts::zeta_shifts`]
//! at the Lagrangian's (Z, {z_r}), ζ itself unturned. Each `(3 n_atom)³`
//! over the caller's coordinates, unsummed; and [`zeta_third`], ζ's third
//! share, T's moved term and k = 2, 1 and 0 at the Lagrangian's ζ. E_ρ's
//! k = 3 and T's, less their moved terms, are the skeleton step's, at the
//! Lagrangian's relaxed density.
//!
//! **ζ's shares a pair at a time.** T is linear in ζ, so D_AB (ζ^C·T) =
//! Σ_p ζ^C_p D_AB T_p, T_p the pair p's ⟨c_s|H|c_r⟩: [`zeta_terms`]' runs
//! go once a pair with a ζ^C, at its one-hot ζ, rather than once a
//! coordinate at ζ^C, the pairs' n(n−1)/2 against the coordinates' 3
//! n_atom, and the block of coordinate C is the pairs' folded on the host.
//! Each pair's block is the QD Hessian's ζ share: ∂²T/∂R∂R, ∂²T/∂R∂λ
//! against the CP columns x^A at [`Rotations::Every`] both ways round,
//! and Λᵀ (∂²T/∂λ∂λ) Λ over them.
//!
//! [`sa_terms::Tenants::z_terms`]: fb_mcscf::sa_terms::Tenants::z_terms
//! [`zeta_terms`]: fb_mcscf::zeta_terms
//! [`zeta_third`]: super::zeta_third

use contracts::debug_requires;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::df_cubic::{K2Inputs, mixture};
use fb_mcscf::exy::Connection;
use fb_mcscf::hessian_explicit::Pieces;
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::third_derivative::{Rotations, ThirdDerivative};
use fb_mcscf::zeta_terms::Polarized;
use fb_mcscf::zeta_terms::xx::Blocks;
use fb_mcscf::zvector::rotating_pairs;
use fb_mcscf::{derivative, fock, home, nac};

use super::{GPU0, Shape, Tenants};
use crate::nevpt2::cubic::{cas_parts, multiplier_z};

/// E_ρ's k = 2, 1 and 0, `z_terms`, `koo_rows`, `multiplier_z` and
/// `zeta_hessian` (the module's) added onto `into`'s seven, each `(3
/// n_atom)³` at `(A n + B) n + C`, at one W.
///
/// On gpu0 under the manager's lock and every GPU's: `average` the state
/// average's point and the CP columns packed at every pair's rotation
/// (`df_cubic`'s k = 1 and 0 take them so, and `z` with a zero Θ at an
/// equal pair), which `columns` holds apart at the weights' rotating
/// pairs; `roots` each root's inputs at its one-hot weights, the same
/// columns ([`mixture`]'s, every pair rotating); `relaxed` the CASSCF
/// operator at the average and `sets` the roots' strings. On the host:
/// `w` the symmetric W, `n_roots²`, of which ρ = diag W; `z` the
/// Lagrangian's (Z, {z_r}, Θ), packed; and a column a coordinate,
/// `lambdas` the first-order multipliers (Z, {z_r}, Θ)^C, packed;
/// `zetas` ζ^C, a value a pair r < s in ζ's layout
/// ([`zeta_terms`]'), zero at a rotating pair, without the chart's shift; `kappa` (κ_nr, κ_oo),
/// `n_mo²` column-major; `shares` b^A's E_ρ, Z and pairs shares summed,
/// the packed pairs; and `x_n` the source term X_N, `n_mo²`. A pair whose
/// ζ^C and shift are zero at every C runs nothing, so where every pair rotates
/// `zeta_hessian` takes no work. ζ's shares run last, and leave the
/// sigma's integrals at C without the core energy
/// ([`xx::Tenants::blocks`]').
///
/// # Errors
/// [`mixture`]'s, [`cas_parts::groups`]', the operator's product's and
/// construction's, [`sa_terms::Tenants::z_terms`]',
/// [`zeta_terms::Tenants::lxy`]', [`zeta_terms::Tenants::lxl`]',
/// [`fock::build`]'s, [`nac::transition_gradient`]'s,
/// [`xx::Tenants::blocks`]', an upload's and a read's, each part holding
/// what came before.
///
/// # Panics
/// If an earlier read through the tenants failed, which took their host
/// end with it. [`mixture`]'s, [`cas_parts::groups`]',
/// [`sa_terms::Tenants::z_terms`]', [`zeta_terms::Tenants::lxy`]' and
/// [`xx::Tenants::blocks`]'.
#[debug_requires(
    eq!(average.point.weights, &tenants.shape.weights[..])
        && eq!(roots.len(), tenants.shape.weights.len())
        && eq!(w.len(), roots.len().pow(2)),
    "the average is the layout's, a root's inputs a weight, W n_roots²"
)]
#[debug_requires(
    eq!(lambdas.len(), tenants.shape.n * z.len())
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
    eq!(
        zetas.len(),
        tenants.shape.n * roots.len() * roots.len().saturating_sub(1) / 2
    ) && eq!(average.lambda.len(), tenants.shape.n * tenants.shape.every)
        && roots
            .iter()
            .all(|root| root.lambda.len() == average.lambda.len()),
    "ζ^C a value a pair and the average's and roots' columns at every pair's rotation, a column a coordinate"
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
    (average, roots, columns): (&K2Inputs<'_>, &[K2Inputs<'_>], &Columns<'_>),
    (w, z): (&[f64], &[f64]),
    (lambdas, zetas, kappa, shares, x_n): (&[f64], &[f64], (&[f64], &[f64]), &[f64], &[f64]),
    into: [&mut [f64]; 7],
) -> Status {
    casscf_turned(
        manager,
        dims,
        held,
        tenants,
        relaxed,
        &Inputs {
            sets,
            average,
            roots,
            columns,
            w,
            z,
            lambdas,
            zetas,
            kappa_nr: kappa.0,
            kappa_oo: kappa.1,
            shares,
            x_n,
        },
        Parts { into, turned: None },
    )
}

/// What [`casscf`] reads, by name: the strings, the points, W, the
/// multipliers and the stacks, each as [`casscf`] takes it.
pub(in crate::nevpt2::cubic) struct Inputs<'a> {
    /// The roots' strings.
    pub(in crate::nevpt2::cubic) sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    /// The state average's point and the CP columns at every pair's rotation.
    pub(in crate::nevpt2::cubic) average: &'a K2Inputs<'a>,
    /// Each root's inputs at its one-hot weights.
    pub(in crate::nevpt2::cubic) roots: &'a [K2Inputs<'a>],
    /// The CP columns at the weights' rotating pairs.
    pub(in crate::nevpt2::cubic) columns: &'a Columns<'a>,
    /// The symmetric W, `n_roots²`.
    pub(in crate::nevpt2::cubic) w: &'a [f64],
    /// The Lagrangian's (Z, {z_r}, Θ), packed.
    pub(in crate::nevpt2::cubic) z: &'a [f64],
    /// (Z, {z_r}, Θ)^C, a column a coordinate.
    pub(in crate::nevpt2::cubic) lambdas: &'a [f64],
    /// ζ^C, a value a pair, a column a coordinate.
    pub(in crate::nevpt2::cubic) zetas: &'a [f64],
    /// κ_nr, `n_mo²` a coordinate.
    pub(in crate::nevpt2::cubic) kappa_nr: &'a [f64],
    /// κ_oo, `n_mo²` a coordinate.
    pub(in crate::nevpt2::cubic) kappa_oo: &'a [f64],
    /// b^A's shares summed, the packed pairs a coordinate.
    pub(in crate::nevpt2::cubic) shares: &'a [f64],
    /// The source term X_N, `n_mo²`.
    pub(in crate::nevpt2::cubic) x_n: &'a [f64],
}

/// What [`casscf_turned`] writes: the seven parts it adds onto and, where
/// the caller keeps it, λ̃^C.
pub(in crate::nevpt2::cubic) struct Parts<'a> {
    /// [`casscf`]'s seven parts, in its order.
    pub(in crate::nevpt2::cubic) into: [&'a mut [f64]; 7],
    /// λ̃^C, a column a coordinate in the operator's layout at every
    /// pair's rotation.
    pub(in crate::nevpt2::cubic) turned: Option<&'a mut [f64]>,
}

/// [`casscf`], λ̃^C left in `parts.turned`, a column a coordinate in the
/// operator's layout at every pair's rotation, for the cross terms dynamic
/// weights add (`docs/nevpt2_cubic.md`, "Dynamic weights").
#[debug_requires(
    eq!(inputs.average.point.weights, &tenants.shape.weights[..]),
    "the average is the layout's, whose tenants keep its weights"
)]
#[track_caller]
pub(in crate::nevpt2::cubic) fn casscf_turned(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    tenants: &mut Tenants<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    inputs: &Inputs<'_>,
    parts: Parts<'_>,
) -> Status {
    let (m, nc, a) = tenants.shape.orbitals;
    let pairs = Pairs::new(m, nc, a)?;
    let size = inputs.z.len();
    let count = pairs.count();
    let lr = inputs.columns.rows;
    let line = Line {
        manager,
        dims,
        inputs,
        pairs,
        orbitals: (m, nc, a),
        r: tenants.shape.weights.len(),
        n: tenants.shape.n,
        size,
        count,
        lr,
        n_theta: size - count - lr,
        wide: tenants.shape.every,
    };
    let Parts {
        into: [e2, e1, e0, z_terms, koo, mz, zeta_hessian],
        turned,
    } = parts;
    line.e_rho(held, tenants, [&mut *e2, &mut *e1, &mut *e0])?;
    let padded = line.z_groups(held, tenants, [&mut *e2, &mut *z_terms])?;
    let every = line.host_roots(held, tenants)?;
    let mut gamma = line.operator_rows(held, tenants, relaxed)?;
    line.multiplier_term(held, tenants, &every, &padded, turned, mz)?;
    line.zeta_shares(held, tenants, &padded, &mut gamma, koo, zeta_hessian)
}

/// What every stage of [`casscf_turned`] reads: the manager's, the inputs
/// and the extents read off them and the layout.
struct Line<'a> {
    manager: &'a EriManager,
    dims: &'a EriDims,
    inputs: &'a Inputs<'a>,
    pairs: Pairs,
    /// `(n_mo, n_core, n_act)`.
    orbitals: (usize, usize, usize),
    /// The roots.
    r: usize,
    /// The coordinates.
    n: usize,
    /// z's length, a column of `lambdas`.
    size: usize,
    /// The packed pairs.
    count: usize,
    /// Every root's CI rows.
    lr: usize,
    /// Θ's length at the rotating pairs.
    n_theta: usize,
    /// A column's length at every pair's rotation.
    wide: usize,
}

/// One pair's shares of ζ's Hessian term on the host: ∂²T/∂R∂R, ∂²T/∂R∂λ
/// and the pair's folded RDMs γ and Γ.
struct PairShares {
    skeleton: Vec<f64>,
    mixed: Vec<f64>,
    rdms: [Vec<f64>; 2],
}

impl Line<'_> {
    /// Adds E_ρ's places at ρ = diag W onto `into`, k = 2, 1 and 0.
    #[track_caller]
    fn e_rho(
        &self,
        held: &mut Held<'_>,
        tenants: &mut Tenants<'_>,
        into: [&mut [f64]; 3],
    ) -> Status {
        let Tenants { mix, sigma, .. } = tenants;
        let (r, w) = (self.r, self.inputs.w);
        let rho: Vec<f64> = (0..r).map(|s| w[s + r * s]).collect();
        mixture(
            self.manager,
            self.dims,
            held,
            (&mut *mix, &mut *sigma, self.inputs.sets),
            (self.inputs.roots, &rho),
            0..self.n,
            into,
        )
    }

    /// Adds the Z terms onto `into` and returns z at every pair's rotation,
    /// Θ zero at an equal pair.
    ///
    /// At a state average groups takes no `cas`, so `into`'s first is its
    /// first slot only in name.
    #[track_caller]
    fn z_groups(
        &self,
        held: &mut Held<'_>,
        tenants: &mut Tenants<'_>,
        into: [&mut [f64]; 2],
    ) -> Result<Vec<f64>> {
        let Tenants {
            k2,
            k10,
            sigma,
            shape,
            ..
        } = tenants;
        let average = self.inputs.average;
        #[expect(
            clippy::disallowed_macros,
            reason = "the null z^x groups takes, λ^x's shape"
        )]
        let zero = vec![0.0; average.lambda.len()];
        // z at every pair's rotation, Θ zero at an equal pair.
        let padded = at_every(self.inputs.z, self.count + self.lr, &shape.weights);
        cas_parts::groups(
            self.manager,
            self.dims,
            held,
            (&mut *k2, &mut *k10, &mut *sigma, self.inputs.sets),
            average,
            (&padded, &zero),
            into,
        )?;
        Ok(padded)
    }

    /// Reads the roots onto the host, for the frame multipliers.
    #[track_caller]
    fn host_roots(&self, held: &mut Held<'_>, tenants: &mut Tenants<'_>) -> Result<Vec<f64>> {
        let (host, lr) = (&mut tenants.host, self.lr);
        let on_gpu = part(&self.inputs.average.point.roots, 0, lr);
        let end = home(host, "the roots'");
        let end = turn_read!(held.gpu(GPU0).stream().download(end, &on_gpu)?)?;
        let every = end[..lr].to_vec();
        *host = Some(end);
        Ok(every)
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
        let (n, size, count, lr) = (self.n, self.size, self.count, self.lr);
        #[expect(
            clippy::disallowed_macros,
            reason = "a packed-pairs column a coordinate, and Θ's rows"
        )]
        let (mut gamma, mut y_theta) = (vec![0.0; n * count], vec![0.0; self.n_theta]);
        for (lambda, rows) in (self.inputs.lambdas.chunks(size)).zip(gamma.chunks_mut(count)) {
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
        Ok(gamma)
    }

    /// Adds the multiplier term at λ̃^C onto `mz`, a coordinate's frame turn
    /// at a time, λ̃^C left in `turned` where the caller keeps it.
    #[track_caller]
    fn multiplier_term(
        &self,
        held: &mut Held<'_>,
        tenants: &mut Tenants<'_>,
        every: &[f64],
        padded: &[f64],
        mut turned: Option<&mut [f64]>,
        mz: &mut [f64],
    ) -> Status {
        let average = self.inputs.average;
        let (n, count, lr) = (self.n, self.count, self.lr);
        #[expect(clippy::disallowed_macros, reason = "one coordinate's n² block")]
        let mut block = vec![0.0; n * n];
        // The CP columns with the equal pairs' θ^A, for an average with any.
        let wide = self.wide;
        let mut stacks: [Vec<f64>; 3] = Default::default();
        #[expect(
            clippy::disallowed_methods,
            reason = "the CP columns' three stacks, a column a coordinate"
        )]
        for column in average.lambda[..n * wide].chunks(wide) {
            stacks[0].extend_from_slice(&column[..count]);
            stacks[1].extend_from_slice(&column[count..count + lr]);
            stacks[2].extend_from_slice(&column[count + lr..]);
        }
        let wide_columns = Columns::new((&stacks[0], &stacks[1], &stacks[2]), (count, lr), n);
        multiplier_z(
            0..n,
            &mut block,
            |c, block| {
                let tilde = self.lambda_tilde(c, &tenants.shape, every, padded);
                if let Some(turned) = turned.as_deref_mut() {
                    turned[c * wide..][..wide].copy_from_slice(&tilde);
                }
                self.z_block(held, tenants, &tilde, &wide_columns, block)
            },
            mz,
        )
    }

    /// Computes λ̃^C at coordinate `c` on the host: λ^C and the frame
    /// multipliers at κ_oo^C + ½ κ_nr^C, at every pair's rotation with Θ
    /// zero at an equal pair, and the CI chart's share.
    fn lambda_tilde(&self, c: usize, shape: &Shape, every: &[f64], padded: &[f64]) -> Vec<f64> {
        let inputs = self.inputs;
        let (m, _, _) = self.orbitals;
        let (m2, size, count, lr) = (m * m, self.size, self.count, self.lr);
        let weights = &shape.weights[..];
        let half: Vec<f64> = (inputs.kappa_oo[c * m2..][..m2].iter())
            .zip(&inputs.kappa_nr[c * m2..][..m2])
            .map(|(o, r)| o + 0.5 * r)
            .collect();
        let mut tilde = cas_parts::frame_multipliers(
            &self.pairs,
            self.orbitals,
            &half,
            &inputs.z[..count],
            (every, weights, (&shape.sets.0, &shape.sets.1)),
        );
        tilde
            .iter_mut()
            .zip(&inputs.lambdas[c * size..][..size])
            .for_each(|(t, l)| *t += l);
        // Every pair's rotation a parameter, Θ zero at an equal pair,
        // and the CI chart's share; `wide` is `size` with no equal pair.
        let mut tilde = at_every(&tilde, count + lr, weights);
        let column = &inputs.average.lambda[c * self.wide..][..self.wide];
        let chart = cas_parts::chart_multipliers((count, lr), column, padded, weights);
        tilde.iter_mut().zip(&chart).for_each(|(t, m)| *t += m);
        tilde
    }

    /// Writes one coordinate's Z terms at λ̃^C, `tilde`, into `block`: along
    /// `wide_columns` at every pair's rotation for an average with an
    /// equal pair, along the inputs' columns otherwise.
    #[track_caller]
    fn z_block(
        &self,
        held: &mut Held<'_>,
        tenants: &mut Tenants<'_>,
        tilde: &[f64],
        wide_columns: &Columns<'_>,
        block: &mut [f64],
    ) -> Status {
        let Tenants {
            sigma,
            explicit,
            walk,
            op: op_tenants,
            connection,
            terms,
            terms_every,
            multiplier,
            host,
            shape,
            ..
        } = tenants;
        let (manager, dims, sets) = (self.manager, self.dims, self.inputs.sets);
        let average = self.inputs.average;
        let weights = &shape.weights[..];
        let (size, lr, wide) = (self.size, self.lr, self.wide);
        let point = average.point;
        let bases = (dims, average.basis);
        let (s_x, h_x) = average.first;
        if let Some(every_terms) = terms_every.as_mut() {
            let mut end = home(host, "the multiplier's");
            end[..wide].copy_from_slice(tilde);
            let end = turn_read!(
                held.gpu(GPU0)
                    .stream()
                    .upload(&mut part_mut(&mut *multiplier, 0, wide), end)?
            )?;
            *host = Some(end);
            let mut op = ThirdDerivative::with_rotations(
                manager,
                (dims, average.basis.0),
                held,
                (point.c, point.h),
                sets,
                (part(&point.roots, 0, lr), weights),
                part(&*multiplier, 0, wide),
                &mut *op_tenants,
                Rotations::Every,
            )?;
            return every_terms.z_terms(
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
                (wide_columns, tilde),
                block,
            );
        }
        let mut end = home(host, "the multiplier's");
        end[..size].copy_from_slice(tilde);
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
            (self.inputs.columns, tilde),
            block,
        )
    }

    /// Adds the κ_oo rows onto `koo` and ζ's Hessian shares at ζ^C and the
    /// CI chart's shift onto `zeta_hessian`, a pair with either at a time
    /// (the module's).
    ///
    /// The shift is the constraint's chart and no response: W^A takes ζ^C
    /// alone, whose ∇_K T joins `gamma`, the operator's rows.
    #[track_caller]
    fn zeta_shares(
        &self,
        held: &mut Held<'_>,
        tenants: &mut Tenants<'_>,
        padded: &[f64],
        gamma: &mut [f64],
        koo: &mut [f64],
        zeta_hessian: &mut [f64],
    ) -> Status {
        let inputs = self.inputs;
        let (m, _, _) = self.orbitals;
        let (n, count, lr) = (self.n, self.count, self.lr);
        let kappa = (inputs.kappa_nr, inputs.kappa_oo);
        let mut turned = cas_parts::zeta_shifts(
            (count, lr),
            inputs.average.lambda,
            padded,
            &tenants.shape.weights,
        );
        (turned.iter_mut().zip(inputs.zetas)).for_each(|(t, z)| *t += z);
        let n_pairs = self.n_pairs();
        let live: Vec<usize> = (0..n_pairs)
            .filter(|&p| (0..n).any(|c| turned[c * n_pairs + p] != 0.0))
            .collect();
        if live.is_empty() {
            let rows = cas_parts::rows(&self.pairs, m, inputs.x_n, kappa, (inputs.shares, gamma));
            koo.iter_mut().zip(rows).for_each(|(k, r)| *k += r);
            return Ok(());
        }
        self.upload_columns(held, tenants)?;
        // ∂²T/∂R∂R and ∂²T/∂R∂λ at each pair's one-hot ζ, then the xx shares:
        // the sigma's integrals are xx's last.
        let mut pair_shares = Vec::new();
        // ζ^C's ∇_K T, W^A's rows beside the operator's.
        #[expect(
            clippy::disallowed_macros,
            reason = "a packed-pairs column a coordinate"
        )]
        let mut zeta_rows = vec![0.0; n * count];
        for &p in &live {
            let shares = self.pair_second(held, tenants, p)?;
            let rows = self.pair_gradient(held, tenants, &shares.rdms)?;
            pair_shares.push(shares);
            for (c, column) in zeta_rows.chunks_mut(count).enumerate() {
                let z = inputs.zetas[c * n_pairs + p];
                column.iter_mut().zip(&rows).for_each(|(g, v)| *g += z * v);
            }
        }
        gamma.iter_mut().zip(&zeta_rows).for_each(|(g, z)| *g += z);
        let rows = cas_parts::rows(&self.pairs, m, inputs.x_n, kappa, (inputs.shares, gamma));
        koo.iter_mut().zip(rows).for_each(|(k, r)| *k += r);
        let folded_blocks = self.folded_blocks(held, tenants, &live, &pair_shares)?;
        #[expect(clippy::disallowed_macros, reason = "one coordinate's n² block")]
        let mut block = vec![0.0; n * n];
        multiplier_z(
            0..n,
            &mut block,
            |c, block| {
                block.fill(0.0);
                for (&p, pair) in live.iter().zip(&folded_blocks) {
                    let z = turned[c * n_pairs + p];
                    block.iter_mut().zip(pair).for_each(|(b, v)| *b += z * v);
                }
                Ok(())
            },
            zeta_hessian,
        )
    }

    /// The pairs r < s of the roots, ζ's length.
    fn n_pairs(&self) -> usize {
        self.r * (self.r - 1) / 2
    }

    /// The one-hot ζ of pair `p`.
    fn one_hot(&self, p: usize) -> Vec<f64> {
        (0..self.n_pairs())
            .map(|q| f64::from(u8::from(q == p)))
            .collect()
    }

    /// Uploads the CP columns x^A at every pair's rotation, the first
    /// root's, a column a coordinate.
    #[track_caller]
    fn upload_columns(&self, held: &mut Held<'_>, tenants: &mut Tenants<'_>) -> Status {
        let Tenants {
            host,
            every: every_columns,
            ..
        } = tenants;
        let (n, every) = (self.n, self.wide);
        let x = &self.inputs.roots[0].lambda[..n * every];
        for (c, column) in x.chunks(every).enumerate() {
            let mut end = home(host, "the columns'");
            end[..every].copy_from_slice(column);
            let end = turn_read!(
                held.gpu(GPU0)
                    .stream()
                    .upload(&mut part_mut(&mut *every_columns, c * every, every), end)?
            )?;
            *host = Some(end);
        }
        Ok(())
    }

    /// Computes ∂²T/∂R∂R and ∂²T/∂R∂λ at pair `p`'s one-hot ζ, and reads
    /// its folded RDMs.
    #[track_caller]
    fn pair_second(
        &self,
        held: &mut Held<'_>,
        tenants: &mut Tenants<'_>,
        p: usize,
    ) -> Result<PairShares> {
        let Tenants {
            sigma,
            explicit,
            walk,
            connection,
            zeta,
            polarized,
            pieces,
            ..
        } = tenants;
        let (manager, dims, sets) = (self.manager, self.dims, self.inputs.sets);
        let average = self.inputs.average;
        let (n, every) = (self.n, self.wide);
        let point = average.point;
        let (s_x, h_x) = average.first;
        #[expect(
            clippy::disallowed_macros,
            reason = "the pair's two shares on the host"
        )]
        let (mut skeleton, mut mixed) = (vec![0.0; n * n], vec![0.0; n * every]);
        let [gamma, gamma2, fock, orbital, ci, hamiltonian] = &mut *polarized;
        let mut halves = Polarized {
            gamma,
            gamma2,
            stacks: derivative::Stacks {
                fock,
                rhs_orbital: orbital,
                rhs_ci: ci,
                rhs_theta: &mut [],
                hamiltonian,
            },
        };
        let (nn, n2, q) = (n * n, dims.n_ao * dims.n_ao, dims.n_aux);
        let (second, rest) = pieces.split_at_mut(nn);
        let (fock_x, rest) = rest.split_at_mut(nn);
        let (twice, rest) = rest.split_at_mut(nn);
        let (density, rest) = rest.split_at_mut(n2);
        let (weight, rest) = rest.split_at_mut(n2);
        let (three_center, rest) = rest.split_at_mut(nn);
        let (cross_coulomb, rest) = rest.split_at_mut(nn);
        let (cross_exchange, rest) = rest.split_at_mut(nn);
        let (cross_active, w_pq) = rest.split_at_mut(nn);
        let zeta_p = self.one_hot(p);
        zeta.lxy(
            manager,
            (dims, average.basis),
            held,
            (&mut *walk, &mut *sigma, sets),
            (&mut *connection, &mut *explicit),
            (s_x, h_x, average.charges),
            average.fit,
            point,
            average.active,
            &zeta_p,
            (
                &mut halves,
                (
                    Connection {
                        second,
                        fock: fock_x,
                        twice,
                        density,
                        weight,
                    },
                    Pieces {
                        three_center,
                        cross_coulomb,
                        cross_exchange,
                        cross_active,
                        w: &mut w_pq[..q * q],
                    },
                ),
            ),
            &mut skeleton,
        )?;
        zeta.lxl(
            manager,
            (dims, average.basis),
            held,
            (&mut *walk, &mut *sigma, sets),
            (s_x, h_x),
            average.fit.1,
            point,
            &zeta_p,
            &halves,
            &mut mixed,
        )?;
        let rdms = [halves.gamma.to_vec(), halves.gamma2.to_vec()];
        Ok(PairShares {
            skeleton,
            mixed,
            rdms,
        })
    }

    /// Uploads a pair's folded RDMs, `rdms`, γ then Γ.
    #[track_caller]
    fn upload_folded(
        held: &mut Held<'_>,
        tenants: &mut Tenants<'_>,
        rdms: &[Vec<f64>; 2],
    ) -> Status {
        let Tenants { host, folded, .. } = tenants;
        for (to, from) in folded.iter_mut().zip(rdms) {
            let mut end = home(host, "the folded RDMs'");
            end[..from.len()].copy_from_slice(from);
            let end = turn_read!(
                held.gpu(GPU0)
                    .stream()
                    .upload(&mut part_mut(to, 0, from.len()), end)?
            )?;
            *host = Some(end);
        }
        Ok(())
    }

    /// Computes ∇_K T_p, the packed pairs: the fock gradient at the pair's
    /// folded RDMs, `rdms`, its core part off.
    #[track_caller]
    fn pair_gradient(
        &self,
        held: &mut Held<'_>,
        tenants: &mut Tenants<'_>,
        rdms: &[Vec<f64>; 2],
    ) -> Result<Vec<f64>> {
        Self::upload_folded(held, tenants, rdms)?;
        let Tenants {
            host,
            folded,
            pair_fock,
            pair_scratch,
            pair_rows,
            ..
        } = tenants;
        let average = self.inputs.average;
        let (m, nc, a) = self.orbitals;
        let (m2, count) = (m * m, self.count);
        let point = average.point;
        let [inactive, active, generalized, gradient] = &mut *pair_fock;
        let end = home(host, "the transition Fock's");
        let (_, end) = fock::build(
            self.manager,
            (self.dims, average.basis.0),
            held,
            (point.h, point.c, m),
            (nc, a),
            average.active,
            (part(&folded[0], 0, a * a), part(&folded[1], 0, a.pow(4))),
            (&mut *pair_scratch, end),
            &mut fock::Matrices {
                inactive: part_mut(inactive, 0, m2),
                active: part_mut(active, 0, m2),
                generalized: part_mut(generalized, 0, m2),
                gradient: part_mut(gradient, 0, count),
            },
        )?;
        *host = Some(end);
        nac::transition_gradient(
            held.gpu(GPU0),
            (m, nc),
            &part(inactive, 0, m2),
            &part(gradient, 0, count),
            &mut part_mut(&mut *pair_rows, 0, count),
        )?;
        let end = home(host, "the transition gradient's");
        let end = turn_read!(
            held.gpu(GPU0)
                .stream()
                .download(end, &part(&*pair_rows, 0, count))?
        )?;
        let rows = end[..count].to_vec();
        *host = Some(end);
        Ok(rows)
    }

    /// Computes each live pair's block of ζ's Hessian share, `n²`: its
    /// ∂²T/∂R∂R, its ∂²T/∂R∂λ against the CP columns both ways round and
    /// the xx share's total.
    #[track_caller]
    fn folded_blocks(
        &self,
        held: &mut Held<'_>,
        tenants: &mut Tenants<'_>,
        live: &[usize],
        pair_shares: &[PairShares],
    ) -> Result<Vec<Vec<f64>>> {
        let average = self.inputs.average;
        let (_, _, a) = self.orbitals;
        let (n, lr, every) = (self.n, self.lr, self.wide);
        let (a2, a4) = (a * a, a.pow(4));
        let point = average.point;
        let x = &self.inputs.roots[0].lambda[..n * every];
        let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(s, t)| s * t).sum::<f64>();
        #[expect(
            clippy::disallowed_macros,
            reason = "the xx share's blocks on the host"
        )]
        let mut four = vec![0.0; 4 * n * n];
        let mut folded_blocks = Vec::new();
        for (&p, shares) in live.iter().zip(pair_shares) {
            let PairShares {
                skeleton,
                mixed,
                rdms,
            } = shares;
            Self::upload_folded(held, tenants, rdms)?;
            let Tenants {
                sigma,
                xx,
                every: every_columns,
                folded,
                ..
            } = &mut *tenants;
            let (orbital, rest) = four.split_at_mut(n * n);
            let (ci, rest) = rest.split_at_mut(n * n);
            let (orbital_ci, total) = rest.split_at_mut(n * n);
            xx.blocks(
                self.manager,
                (self.dims, average.basis.0),
                held,
                (&mut *sigma, self.inputs.sets),
                (point.h, point.c, part(&point.roots, 0, lr)),
                average.active,
                (
                    &self.one_hot(p),
                    (part(&folded[0], 0, a2), part(&folded[1], 0, a4)),
                ),
                &part(&*every_columns, 0, n * every),
                &mut Blocks {
                    orbital,
                    ci,
                    orbital_ci,
                    total: &mut *total,
                },
            )?;
            let block: Vec<f64> = (0..n * n)
                .map(|ab| {
                    let (a, b) = (ab / n, ab % n);
                    let (m_a, m_b) = (&mixed[a * every..][..every], &mixed[b * every..][..every]);
                    let (x_a, x_b) = (&x[a * every..][..every], &x[b * every..][..every]);
                    skeleton[ab] + dot(x_b, m_a) + dot(x_a, m_b) + total[a + n * b]
                })
                .collect();
            folded_blocks.push(block);
        }
        Ok(folded_blocks)
    }
}

/// `column` at every pair's rotation, from Θ at the rotating pairs alone
/// past `head`: Θ zero at an equal pair.
fn at_every(column: &[f64], head: usize, weights: &[f64]) -> Vec<f64> {
    let mut theta = column[head..].iter();
    let every = rotating_pairs(weights).map(|rotates| if rotates { theta.next() } else { None });
    (column[..head].iter().copied())
        .chain(every.map(|theta| theta.copied().unwrap_or(0.0)))
        .collect()
}
