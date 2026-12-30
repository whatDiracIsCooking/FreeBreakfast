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
use fb_core::error_handling::Status;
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

use super::{GPU0, Tenants};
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
    reason = "mixture's, groups' and the Z terms': the manager's, the tenants and the operator, the points, W and the multipliers, the stacks and the parts"
)]
#[expect(clippy::type_complexity, reason = "the host stacks, spelled out once")]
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
        (tenants, relaxed, sets),
        (average, roots, columns),
        (w, z),
        (lambdas, zetas, kappa, shares, x_n),
        None,
        into,
    )
}

/// [`casscf`], λ̃^C left in `turned`, a column a coordinate in the
/// operator's layout at every pair's rotation, for the cross terms dynamic
/// weights add (`docs/nevpt2_cubic.md`, "Dynamic weights").
#[debug_requires(
    eq!(average.point.weights, &tenants.shape.weights[..]),
    "the average is the layout's, whose tenants keep its weights"
)]
#[expect(clippy::too_many_arguments, reason = "casscf's, and λ̃^C")]
#[expect(clippy::type_complexity, reason = "casscf's")]
#[expect(
    clippy::too_many_lines,
    reason = "E_ρ, the Z terms, the operator rows and the multiplier term, in order"
)]
#[track_caller]
pub(in crate::nevpt2::cubic) fn casscf_turned(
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
    mut turned: Option<&mut [f64]>,
    into: [&mut [f64]; 7],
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
        terms_every,
        multiplier,
        coupled,
        host,
        zeta,
        xx,
        every: every_columns,
        folded,
        polarized,
        pieces,
        pair_fock,
        pair_scratch,
        pair_rows,
        shape,
        ..
    } = tenants;
    let (m, nc, a) = shape.orbitals;
    let pairs = Pairs::new(m, nc, a)?;
    let weights = &shape.weights[..];
    let r = weights.len();
    let (n, m2, size) = (shape.n, m * m, z.len());
    let count = pairs.count();
    let lr = columns.rows;
    let n_theta = size - count - lr;
    let [e2, e1, e0, z_terms, koo, mz, zeta_hessian] = into;

    // E_ρ's places at ρ = diag W.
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
    #[expect(
        clippy::disallowed_macros,
        reason = "the null z^x groups takes, λ^x's shape"
    )]
    let zero = vec![0.0; average.lambda.len()];
    // z at every pair's rotation, Θ zero at an equal pair.
    let padded = at_every(z, count + lr, weights);
    cas_parts::groups(
        manager,
        dims,
        held,
        (&mut *k2, &mut *k10, &mut *sigma, sets),
        average,
        (&padded, &zero),
        [&mut *e2, &mut *z_terms],
    )?;

    // The roots on the host, for the frame multipliers.
    let on_gpu = part(&average.point.roots, 0, lr);
    let end = home(host, "the roots'");
    let end = turn_read!(held.gpu(GPU0).stream().download(end, &on_gpu)?)?;
    let every = end[..lr].to_vec();
    *host = Some(end);

    // W^A's operator rows at λ^A, the coupled product's orbital rows.
    #[expect(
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

    // The multiplier term at λ̃^C, a coordinate's frame turn at a time.
    let point = average.point;
    let bases = (dims, average.basis);
    let (s_x, h_x) = average.first;
    #[expect(clippy::disallowed_macros, reason = "one coordinate's n² block")]
    let mut block = vec![0.0; n * n];
    // The CP columns with the equal pairs' θ^A, for an average with any.
    let wide = shape.every;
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
            // Every pair's rotation a parameter, Θ zero at an equal pair,
            // and the CI chart's share; `wide` is `size` with no equal pair.
            let mut tilde = at_every(&tilde, count + lr, weights);
            let column = &average.lambda[c * wide..][..wide];
            let chart = cas_parts::chart_multipliers((count, lr), column, &padded, weights);
            tilde.iter_mut().zip(&chart).for_each(|(t, m)| *t += m);
            if let Some(turned) = turned.as_deref_mut() {
                turned[c * wide..][..wide].copy_from_slice(&tilde);
            }
            if let Some(every_terms) = terms_every.as_mut() {
                let mut end = home(host, "the multiplier's");
                end[..wide].copy_from_slice(&tilde);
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
                    (&wide_columns, &tilde),
                    block,
                );
            }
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
    )?;

    // ζ's Hessian shares at ζ^C and the CI chart's shift, a pair with
    // either at a time (the module's). The shift is the constraint's chart
    // and no response: W^A takes ζ^C alone.
    let mut turned = cas_parts::zeta_shifts((count, lr), average.lambda, &padded, weights);
    turned.iter_mut().zip(zetas).for_each(|(t, z)| *t += z);
    let n_pairs = r * (r - 1) / 2;
    let live: Vec<usize> = (0..n_pairs)
        .filter(|&p| (0..n).any(|c| turned[c * n_pairs + p] != 0.0))
        .collect();
    if live.is_empty() {
        let rows = cas_parts::rows(&pairs, m, x_n, kappa, (shares, &gamma));
        koo.iter_mut().zip(rows).for_each(|(k, r)| *k += r);
        return Ok(());
    }
    let (every, (a2, a4)) = (shape.every, (a * a, a.pow(4)));
    let x = &roots[0].lambda[..n * every];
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
    // ∂²T/∂R∂R and ∂²T/∂R∂λ at each pair's one-hot ζ, then the xx shares:
    // the sigma's integrals are xx's last.
    let one_hot =
        |p: usize| -> Vec<f64> { (0..n_pairs).map(|q| f64::from(u8::from(q == p))).collect() };
    let mut pair_blocks = Vec::new();
    let mut pair_rdms = Vec::new();
    // ζ^C's ∇_K T, W^A's rows beside the operator's.
    #[expect(
        clippy::disallowed_macros,
        reason = "a packed-pairs column a coordinate"
    )]
    let mut zeta_rows = vec![0.0; n * count];
    for &p in &live {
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
        let zeta_p = one_hot(p);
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
        pair_rdms.push([halves.gamma.to_vec(), halves.gamma2.to_vec()]);
        pair_blocks.push((skeleton, mixed));
        // ∇_K T_p: the fock gradient at the pair's folded RDMs, its core
        // part off.
        for (to, from) in folded.iter_mut().zip(&pair_rdms[pair_rdms.len() - 1]) {
            let mut end = home(host, "the folded RDMs'");
            end[..from.len()].copy_from_slice(from);
            let end = turn_read!(
                held.gpu(GPU0)
                    .stream()
                    .upload(&mut part_mut(to, 0, from.len()), end)?
            )?;
            *host = Some(end);
        }
        let [inactive, active, generalized, gradient] = &mut *pair_fock;
        let end = home(host, "the transition Fock's");
        let (_, end) = fock::build(
            manager,
            (dims, average.basis.0),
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
        for (c, column) in zeta_rows.chunks_mut(count).enumerate() {
            let z = zetas[c * n_pairs + p];
            column.iter_mut().zip(&rows).for_each(|(g, v)| *g += z * v);
        }
    }
    gamma.iter_mut().zip(&zeta_rows).for_each(|(g, z)| *g += z);
    let rows = cas_parts::rows(&pairs, m, x_n, kappa, (shares, &gamma));
    koo.iter_mut().zip(rows).for_each(|(k, r)| *k += r);
    let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(s, t)| s * t).sum::<f64>();
    #[expect(
        clippy::disallowed_macros,
        reason = "the xx share's blocks on the host"
    )]
    let mut four = vec![0.0; 4 * n * n];
    let mut folded_blocks = Vec::new();
    for ((&p, (skeleton, mixed)), rdms) in live.iter().zip(&pair_blocks).zip(&pair_rdms) {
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
        let (orbital, rest) = four.split_at_mut(n * n);
        let (ci, rest) = rest.split_at_mut(n * n);
        let (orbital_ci, total) = rest.split_at_mut(n * n);
        xx.blocks(
            manager,
            (dims, average.basis.0),
            held,
            (&mut *sigma, sets),
            (point.h, point.c, part(&point.roots, 0, lr)),
            average.active,
            (
                &one_hot(p),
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

/// `column` at every pair's rotation, from Θ at the rotating pairs alone
/// past `head`: Θ zero at an equal pair.
fn at_every(column: &[f64], head: usize, weights: &[f64]) -> Vec<f64> {
    let mut theta = column[head..].iter();
    let every = rotating_pairs(weights).map(|rotates| if rotates { theta.next() } else { None });
    (column[..head].iter().copied())
        .chain(every.map(|theta| theta.copied().unwrap_or(0.0)))
        .collect()
}
